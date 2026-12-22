"""Localhost avatar dashboard: push-to-talk, in-memory reply audio, human handoff, HTTP routes."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from handoff.router import StubHandoffTarget
from pipeline import web_demo
from pipeline.voice_session import SpokenTurn
from session.state import SessionState
from tts import SAMPLE_RATE as SPEAKER_RATE


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeStream.last = self

    def start(self):
        self.kwargs["callback"](np.ones((4, 1), dtype="float32"))

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture
def board(monkeypatch):
    monkeypatch.setattr(web_demo.sd, "InputStream", FakeStream)
    state = SessionState(session_id="demo-abc12345")
    return web_demo.Dashboard(state, StubHandoffTarget(), input_device="meet_sink.monitor")


def test_talk_start_stop_queues_one_turn_from_chosen_device(board):
    board.start_talking()
    assert board.snapshot()["status"] == "listening"
    board.stop_talking()

    assert FakeStream.last.kwargs["device"] == "meet_sink.monitor"
    assert board.snapshot()["status"] == "thinking"
    turn = board.turns.get_nowait()
    assert turn.shape == (4,)


def test_mic_level_follows_input_while_listening(board):
    assert board.snapshot()["mic_level"] == 0
    board.start_talking()  # fake stream feeds one block of ones
    assert board.snapshot()["mic_level"] == pytest.approx(1.0)
    board.stop_talking()
    assert board.snapshot()["mic_level"] == 0


def test_stop_without_start_queues_nothing(board):
    board.stop_talking()
    assert board.turns.empty()


def test_reply_audio_is_kept_in_memory_as_wav(board):
    board.heard("Do you have family SUVs?")
    board.add_reply(SpokenTurn(text="I'm an AI assistant.", chunks=[("Hi", np.zeros(240))]))

    snap = board.snapshot()
    assert snap["status"] == "ready"
    assert [m["role"] for m in snap["transcript"]] == ["visitor", "assistant"]
    audio_id = snap["transcript"][1]["audio"][0]
    data, rate = sf.read(io.BytesIO(board.audio[audio_id]))
    assert rate == SPEAKER_RATE
    assert len(data) == 240


def make_video_board(monkeypatch, render, idle=b"IDLE"):
    monkeypatch.setattr(web_demo.sd, "InputStream", FakeStream)
    state = SessionState(session_id="demo-abc12345")
    return web_demo.Dashboard(state, StubHandoffTarget(), render=render, idle=idle)


def test_each_sentence_is_rendered_as_its_own_clip(monkeypatch):
    seen = []
    board = make_video_board(monkeypatch, lambda audio: seen.append(len(audio)) or b"MP4")
    board.add_reply(
        SpokenTurn(text="Hi. Hello.", chunks=[("Hi.", np.zeros(100)), ("Hello.", np.zeros(50))])
    )

    assert seen == [100, 50]  # one render per sentence, in order
    entry = board.snapshot()["transcript"][0]
    assert entry["video"] == [0, 1]
    assert board.video[0] == board.video[1] == b"MP4"
    assert board.snapshot()["video"] is True


def test_first_clip_is_published_before_the_next_renders(monkeypatch):
    seen_while_rendering = []

    def render(audio):
        snap = board.snapshot()  # must not deadlock: rendering runs outside the lock
        seen_while_rendering.append(snap["transcript"][0]["video"] if snap["transcript"] else None)
        return b"MP4"

    board = make_video_board(monkeypatch, render)
    board.add_reply(
        SpokenTurn(text="Hi. Hello.", chunks=[("Hi.", np.zeros(100)), ("Hello.", np.zeros(50))])
    )

    assert seen_while_rendering == [[], [0]]  # text shows at once; clip 0 is playable during clip 1


def test_failed_sentence_render_falls_back_to_that_sentence_audio(monkeypatch):
    calls = []

    def flaky(audio):
        calls.append(len(audio))
        if len(calls) == 1:
            raise RuntimeError("renderer down")
        return b"MP4"

    board = make_video_board(monkeypatch, flaky)
    board.add_reply(
        SpokenTurn(text="Hi. Hello.", chunks=[("Hi.", np.zeros(10)), ("Hello.", np.zeros(20))])
    )

    entry = board.snapshot()["transcript"][0]
    assert entry["audio"] == [0, 1]
    assert entry["video"] == [None, 0]  # None: play audio[0] instead


def test_no_renderer_means_no_video(board):
    board.add_reply(SpokenTurn(text="Hi.", chunks=[("Hi.", np.zeros(10))]))
    assert board.snapshot()["video"] is False
    assert "video" not in board.snapshot()["transcript"][0]


def test_video_and_idle_routes(monkeypatch):
    board = make_video_board(monkeypatch, lambda audio: b"MP4")
    board.add_reply(SpokenTurn(text="Hi.", chunks=[("Hi.", np.zeros(10))]))
    with running(board) as base:
        clip = urllib.request.urlopen(base + "/video/0")
        assert clip.headers["Content-Type"] == "video/mp4" and clip.read() == b"MP4"
        assert urllib.request.urlopen(base + "/idle").read() == b"IDLE"
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/video/7")
        assert missing.value.code == 404


def test_idle_route_404_without_clip(board):
    with running(board) as base:
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/idle")
        assert missing.value.code == 404


def test_human_button_dispatches_one_ticket(board):
    board.request_human()
    board.request_human()

    assert len(board.crm.dispatched) == 1
    assert board.crm.dispatched[0]["trigger"] == "explicit_human_request"
    assert board.snapshot()["human_requested"] is True


@contextlib.contextmanager
def running(board):
    server = web_demo.make_server(board, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_server_binds_localhost_only(board):
    server = web_demo.make_server(board, port=0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_rejects_foreign_host_and_origin(board):
    """DNS rebinding: a site pointing its own name at 127.0.0.1 must not read or drive the demo."""
    import http.client

    with running(board) as base:
        port = int(base.rsplit(":", 1)[1])

        def call(method, path, headers):
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request(method, path, headers=headers)
            return conn.getresponse().status

        evil = f"evil.example:{port}"
        assert call("GET", "/state", {"Host": evil}) == 403
        assert call("POST", "/human", {"Host": evil, "Origin": "http://" + evil}) == 403
        local = f"127.0.0.1:{port}"
        assert call("POST", "/human", {"Host": local, "Origin": "http://evil.example"}) == 403
        assert board.crm.dispatched == []
        assert call("GET", "/state", {"Host": f"localhost:{port}"}) == 200


def test_http_routes(board):
    board.add_reply(SpokenTurn(text="Hello.", chunks=[("Hello.", np.zeros(10))]))
    with running(board) as base:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "AI Assistant" in page and "Talk to a human" in page

        state = json.load(urllib.request.urlopen(base + "/state"))
        audio_id = state["transcript"][0]["audio"][0]
        wav = urllib.request.urlopen(f"{base}/audio/{audio_id}")
        assert wav.headers["Content-Type"] == "audio/wav"

        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/audio/999")
        assert missing.value.code == 404

        urllib.request.urlopen(urllib.request.Request(base + "/human", method="POST"))
        assert len(board.crm.dispatched) == 1


# --- ultrareview fixes -------------------------------------------------------


def test_button_skips_when_a_spoken_request_already_sent_a_ticket(board):
    board.state.handoff_dispatch_id = "STUB-HANDOFF-0001"  # sent by the voice path
    board.request_human()
    assert board.crm.dispatched == []


def test_button_records_its_ticket_on_the_session(board):
    board.request_human()
    assert board.state.handoff_dispatch_id == "STUB-HANDOFF-0001"


def test_start_while_listening_discards_the_stale_capture(board):
    board.start_talking()
    board._on_audio(np.ones((10, 1), dtype="float32"))  # orphaned capture, e.g. page reloaded
    board.start_talking()  # fresh press: start over, never send the backlog
    board.stop_talking()
    assert board.turns.get_nowait().shape == (4,)


def fresh_sessions(board):
    """Give the board a session factory; returns the turn iterators each new session got."""
    loops = []

    def new_session(turns, language="en"):
        loops.append(turns)
        return SessionState(session_id=f"demo-{len(loops):08d}", language=language)

    board._new_session = new_session
    return loops


def test_new_conversation_forgets_the_previous_visitor(board):
    loops = fresh_sessions(board)
    old_state, old_turns = board.state, board.audio_turns()
    board.heard("My budget is around thirty thousand.")
    board.add_reply(SpokenTurn(text="Thanks.", chunks=[("Thanks.", np.zeros(10))]))
    board.request_human()
    board.start_talking()  # mid-capture when the next visitor loads the page

    board.new_conversation()

    snap = board.snapshot()
    assert snap["transcript"] == [] and board.audio == {} and board.video == {}
    assert snap["status"] == "starting" and snap["mic_level"] == 0
    assert board.state is not old_state and not snap["human_requested"]
    assert board.state.handoff_dispatch_id is None
    assert list(old_turns) == []  # the old voice loop ends; it never gets the new turns
    board.start_talking()
    board.stop_talking()
    assert next(loops[0]).shape == (4,)  # the new loop does


def test_late_output_from_the_old_conversation_is_dropped(board):
    fresh_sessions(board)
    old_state = board.state
    board.new_conversation()
    board.heard("Hello?", old_state)
    board.add_reply(SpokenTurn(text="Hi.", chunks=[("Hi.", np.zeros(10))]), old_state)
    assert board.snapshot()["transcript"] == [] and board.audio == {}
    assert board.snapshot()["status"] == "starting"


def test_recording_is_capped(board, monkeypatch):
    monkeypatch.setattr(web_demo, "MAX_TALK_SAMPLES", 6)
    board.start_talking()  # fake stream feeds 4 samples
    with pytest.raises(web_demo.sd.CallbackStop):
        board._on_audio(np.ones((4, 1), dtype="float32"))
    board.stop_talking()
    assert board.turns.get_nowait().shape == (6,)


def test_unopenable_mic_reports_an_error_and_recovers(board, monkeypatch):
    def no_device(**kwargs):
        raise ValueError("No input device matching 'meet_sink.monitor'")

    monkeypatch.setattr(web_demo.sd, "InputStream", no_device)
    with pytest.raises(ValueError):
        board.start_talking()
    assert board.snapshot()["status"] == "mic_error"
    board.stop_talking()
    assert board.turns.empty()

    monkeypatch.setattr(web_demo.sd, "InputStream", FakeStream)
    board.start_talking()
    assert board.snapshot()["status"] == "listening"


def test_turn_with_no_speech_says_it_missed(board):
    board.start_talking()
    board.stop_talking()  # queues a turn: status "thinking"
    board.turns.put(None)
    turns = board.audio_turns()
    next(turns)  # the voice loop takes it, transcribes nothing, and skips it without a reply
    assert board.snapshot()["status"] == "thinking"
    list(turns)  # loop asks for the next turn: the previous one is finished
    assert board.snapshot()["status"] == "missed"  # page: "Didn't catch that"
    board.start_talking()  # the visitor simply tries again
    assert board.snapshot()["status"] == "listening"


def test_replied_turn_does_not_say_missed(board):
    board.start_talking()
    board.stop_talking()
    board.turns.put(None)
    turns = board.audio_turns()
    next(turns)
    board.add_reply(SpokenTurn(text="Hi.", chunks=[("Hi.", np.zeros(10))]))
    list(turns)
    assert board.snapshot()["status"] == "ready"


def test_dead_voice_loop_stays_in_error(board):
    board.fail()
    with pytest.raises(RuntimeError):
        board.start_talking()
    board.stop_talking()
    assert board.snapshot()["status"] == "error"
    assert board.turns.empty()


def test_reply_finishing_while_listening_keeps_listening(board):
    board.start_talking()
    board.add_reply(SpokenTurn(text="Hi.", chunks=[("Hi.", np.zeros(10))]))
    assert board.snapshot()["status"] == "listening"


def test_talk_start_failure_returns_500_and_new_conversation_route(board, monkeypatch):
    fresh_sessions(board)

    def no_device(**kwargs):
        raise ValueError("no device")

    with running(board) as base:

        def post(path):
            return urllib.request.urlopen(urllib.request.Request(base + path, method="POST"))

        monkeypatch.setattr(web_demo.sd, "InputStream", no_device)
        with pytest.raises(urllib.error.HTTPError) as failed:
            post("/talk/start")
        assert failed.value.code == 500

        monkeypatch.setattr(web_demo.sd, "InputStream", FakeStream)
        post("/talk/start")
        post("/conversation/new")
        assert board.snapshot()["status"] == "starting"
        assert board.snapshot()["mic_level"] == 0


def test_vad_loads_before_talkinghead(monkeypatch):
    """talkinghead switches onnxruntime to a global thread pool; Silero VAD must load first."""
    import sys
    import types

    order = []
    monkeypatch.setattr(web_demo, "transcribe", lambda samples: order.append("vad") or "")

    class FakeAvatar:
        def __init__(self, photo):
            order.append("talkinghead")

        def idle(self, out, duration):
            open(out, "wb").write(b"IDLE")

    monkeypatch.setitem(sys.modules, "ampixa_talkinghead", types.SimpleNamespace(Avatar=FakeAvatar))
    _, idle = web_demo.make_talkinghead("photo.webp")

    assert order == ["vad", "talkinghead"]
    assert idle == b"IDLE"


def test_closing_the_tab_summarizes_then_deletes_the_conversation(board, capsys):
    old_turns = board.audio_turns()
    board.state.set_budget(max_usd=30000, raw_note="call me")
    board.state.add_vehicle("STK-1001")
    board.heard("Do you have the Highlander in blue?")
    board.add_reply(SpokenTurn(text="Let me check.", chunks=[("Let me check.", np.zeros(10))]))
    board.request_human()
    old_state = board.state

    board.end_conversation()

    line = capsys.readouterr().out.strip()
    assert line.startswith("Conversation summary: ")
    summary = json.loads(line.removeprefix("Conversation summary: "))
    assert summary["visitor_turns"] == 1 and summary["handoff_ticket"] == "STUB-HANDOFF-0001"
    assert summary["budget"]["max_usd"] == 30000 and summary["vehicles_discussed"] == ["STK-1001"]
    assert "Highlander" not in line and "Let me check" not in line and "call me" not in line
    snap = board.snapshot()
    assert snap["transcript"] == [] and board.audio == {} and board.video == {}
    assert snap["status"] == "ended" and board.state is not old_state
    assert list(old_turns) == []  # the voice loop ends and scrubs its session
    board.add_reply(SpokenTurn(text="Late.", chunks=[("Late.", np.zeros(10))]), old_state)
    assert board.snapshot()["transcript"] == []


def test_no_summary_when_nobody_spoke(board, capsys):
    board.add_reply(SpokenTurn(text="Hello!", chunks=[("Hello!", np.zeros(10))]))  # greeting only
    board.end_conversation()
    assert capsys.readouterr().out == ""
    assert board.snapshot()["transcript"] == []


def test_end_route_accepts_a_beacon(board):
    with running(board) as base:
        req = urllib.request.Request(
            base + "/conversation/end", data=b"", method="POST", headers={"Origin": base}
        )
        assert urllib.request.urlopen(req).status == 200
    assert board.snapshot()["status"] == "ended"


TEST_PASSWORD = "synthetic-test-pass"  # test-only account, never a real login


def desk_board(tmp_path):
    from pipeline.rep_desk import RepDesk
    from session.consent import ConsentGate

    gate = ConsentGate(session_id="demo-abc12345", log_dir=tmp_path)
    state = SessionState(session_id="demo-abc12345", consent_gate=gate)
    desk = RepDesk()
    return web_demo.Dashboard(state, desk), desk


def rep_auth_for_tests(photo=None):
    from pipeline.rep_auth import RepAuth, hash_password

    return RepAuth("rep1", hash_password(TEST_PASSWORD), display_name="Jordan Lee", photo=photo)


class Client:
    """Talks to the test server; a signed-in client sends the rep session cookie."""

    def __init__(self, base, token=None, board=None):
        self.base, self.token, self.board = base, token, board

    def _open(self, req):
        cookies = []
        if self.token:
            cookies.append(f"rep_session={self.token}")
        if self.board is not None:  # the visitor's own page holds its conversation's key
            cookies.append(f"visitor_key={self.board.visitor_key}")
        if cookies:
            req.add_header("Cookie", "; ".join(cookies))
        return urllib.request.urlopen(req)

    def get(self, path):
        return self._open(urllib.request.Request(self.base + path))

    def json(self, path):
        return json.loads(self.get(path).read())

    def post(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        return self._open(urllib.request.Request(self.base + path, data=data, method="POST"))


@contextlib.contextmanager
def web_demo_server(board, desk, auth=None):
    auth = auth or rep_auth_for_tests()
    server = web_demo.make_server(board, port=0, desk=desk, auth=auth)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield Client(base, board=board), Client(base, auth.login("rep1", TEST_PASSWORD))
    finally:
        server.shutdown()
        server.server_close()


def test_rep_gets_the_call_with_facts_only_without_consent(tmp_path):
    board, desk = desk_board(tmp_path)
    board.state.begin_turn("Do you have a blue Highlander?")
    board.state.add_vehicle("STK-1001")

    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        tickets = rep.json("/rep/state")

    payload = tickets[0]["payload"]
    assert tickets[0]["status"] == "ringing"
    assert payload["qualification_summary"]["vehicles_discussed"] == ["STK-1001"]
    assert payload["personal_data_included"] is False and payload["personal_context"] is None
    assert "Highlander" not in json.dumps(tickets)
    assert board.snapshot()["rep"]["status"] == "ringing"
    assert not board.snapshot()["shared_with_rep"]


def test_rep_sees_the_transcript_only_after_the_visitor_agrees(tmp_path):
    board, desk = desk_board(tmp_path)
    board.state.begin_turn("Before agreeing: hello")  # not kept: no consent yet

    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/consent/share")
        board.state.begin_turn("Do you have a blue Highlander?")
        board.state.record_assistant_turn("I can check our verified inventory for that.")
        visitor.post("/human")
        tickets = rep.json("/rep/state")
        rep.post(f"/rep/{tickets[0]['id']}/done")
        assert rep.json("/rep/state") == []

    turns = tickets[0]["payload"]["personal_context"]["turns"]
    assert [t["content"] for t in turns] == [
        "Do you have a blue Highlander?",
        "I can check our verified inventory for that.",
    ]
    assert tickets[0]["payload"]["consent_timestamp_utc"] is not None
    assert board.snapshot()["shared_with_rep"]
    assert list(tmp_path.glob("*.consent.jsonl"))  # consent recorded with a timestamp


def test_accepting_hands_over_the_ai_leaves_and_the_visitor_sees_the_rep(tmp_path):
    photo = tmp_path / "rep.jpg"
    photo.write_bytes(b"\xff\xd8synthetic-jpeg")
    board, desk = desk_board(tmp_path)
    old_turns = board.audio_turns()

    with web_demo_server(board, desk, rep_auth_for_tests(photo=str(photo))) as (visitor, rep):
        with pytest.raises(urllib.error.HTTPError) as hidden:
            visitor.get("/rep/photo")  # nobody has joined this visitor yet
        assert hidden.value.code == 404
        assert "rep_profile" not in visitor.json("/state")

        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        rep.post(f"/rep/{ticket}/accept")

        state = visitor.json("/state")
        assert state["status"] == "handed_over"
        assert state["rep"] == {"id": ticket, "status": "accepted"}
        assert state["rep_profile"] == {"name": "Jordan Lee", "photo": True}
        assert state["transcript"][-1]["text"] == web_demo.AI_LEFT_TEXT
        assert visitor.get("/rep/photo").read() == b"\xff\xd8synthetic-jpeg"
        with pytest.raises(urllib.error.HTTPError) as refused:
            visitor.post("/talk/start")  # the AI has left: no more push-to-talk
        assert refused.value.code == 500

    assert list(old_turns) == []  # the voice loop ends
    board.add_reply(SpokenTurn(text="Late.", chunks=[("Late.", np.zeros(10))]), board.state)
    assert board.snapshot()["transcript"][-1]["text"] == web_demo.AI_LEFT_TEXT  # dropped


def test_call_setup_messages_pass_between_rep_and_visitor(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        with pytest.raises(urllib.error.HTTPError) as early:
            rep.post(f"/call/{ticket}/rep", {"type": "offer", "sdp": "v=0"})
        assert early.value.code == 500  # not accepted yet: no call
        rep.post(f"/rep/{ticket}/accept")

        rep.post(f"/call/{ticket}/rep", {"type": "offer", "sdp": "v=0 offer"})
        assert visitor.json(f"/call/{ticket}/visitor") == [{"type": "offer", "sdp": "v=0 offer"}]
        assert visitor.json(f"/call/{ticket}/visitor") == []  # delivered once
        visitor.post(f"/call/{ticket}/visitor", {"type": "answer", "sdp": "v=0 answer"})
        assert rep.json(f"/call/{ticket}/rep") == [{"type": "answer", "sdp": "v=0 answer"}]

        for bad in ({"type": "script"}, {"type": "offer", "sdp": "x" * 40_000}, ["offer"]):
            with pytest.raises(urllib.error.HTTPError) as refused:
                visitor.post(f"/call/{ticket}/visitor", bad)
            assert refused.value.code in (413, 500)

        rep.post(f"/rep/{ticket}/done")
        with pytest.raises(urllib.error.HTTPError) as over:
            visitor.get(f"/call/{ticket}/visitor")
        assert over.value.code == 404  # ticket closed: the visitor's page ends the call


def test_rep_desk_needs_sign_in(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        assert b"Employee sign-in" in visitor.get("/rep").read()  # login form, not the desk
        assert b"Sales Desk" in rep.get("/rep").read() and b"Sign out" in rep.get("/rep").read()
        for path, call in (
            ("/rep/state", visitor.get),
            (f"/rep/{ticket}/accept", visitor.post),
            (f"/call/{ticket}/rep", visitor.get),
        ):
            with pytest.raises(urllib.error.HTTPError) as denied:
                call(path)
            assert denied.value.code == 401
        assert board.snapshot()["rep"]["status"] == "ringing"  # nothing changed


def test_sign_in_sets_a_strict_cookie_and_sign_out_ends_it(tmp_path):
    board, desk = desk_board(tmp_path)
    auth = rep_auth_for_tests()
    with web_demo_server(board, desk, auth) as (visitor, _):

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        opener = urllib.request.build_opener(NoRedirect)

        def sign_in(password):
            body = urllib.parse.urlencode({"username": "rep1", "password": password}).encode()
            req = urllib.request.Request(visitor.base + "/rep/login", data=body, method="POST")
            with pytest.raises(urllib.error.HTTPError) as moved:
                opener.open(req)
            return moved.value

        wrong = sign_in("not-the-password")
        assert wrong.code == 303 and wrong.headers["Location"] == "/rep?failed"
        assert wrong.headers["Set-Cookie"] is None
        assert b"Wrong username or password." in visitor.get("/rep?failed").read()

        ok = sign_in(TEST_PASSWORD)
        cookie = ok.headers["Set-Cookie"]
        assert ok.headers["Location"] == "/rep"
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        token = cookie.split(";")[0].split("=", 1)[1]
        assert auth.check(token)

        req = urllib.request.Request(visitor.base + "/rep/logout", method="POST")
        req.add_header("Cookie", f"rep_session={token}")
        with pytest.raises(urllib.error.HTTPError):
            opener.open(req)
        assert not auth.check(token)


def test_rep_page_and_bad_ticket_routes(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (_, rep):
        with pytest.raises(urllib.error.HTTPError) as unknown_verb:
            rep.post("/rep/DESK-0001/ignore")
        assert unknown_verb.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as unknown_ticket:
            rep.post("/rep/DESK-9999/accept")
        assert unknown_ticket.value.code == 500


def test_rep_routes_are_off_without_a_desk(board):
    with running(board) as base:
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/rep")
        assert missing.value.code == 404


def test_desk_is_never_served_without_sign_in(board):
    from pipeline.rep_desk import RepDesk

    with pytest.raises(ValueError):
        web_demo.make_server(board, port=0, desk=RepDesk())


def test_visitor_side_of_a_call_needs_that_visitors_key(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        rep.post(f"/rep/{ticket}/accept")
        rep.post(f"/call/{ticket}/rep", {"type": "offer", "sdp": "v=0"})

        stranger = Client(visitor.base)  # another local page: no key for this conversation
        for call in (
            lambda: stranger.get(f"/call/{ticket}/visitor"),
            lambda: stranger.post(f"/call/{ticket}/visitor", {"type": "bye"}),
        ):
            with pytest.raises(urllib.error.HTTPError) as denied:
                call()
            assert denied.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as other:
            visitor.get("/call/DESK-000000000000/visitor")  # not this visitor's ticket
        assert other.value.code == 404
        assert visitor.json(f"/call/{ticket}/visitor") == [{"type": "offer", "sdp": "v=0"}]
    assert ticket.startswith("DESK-") and len(ticket) == 17  # random, not a counter


def test_new_conversation_hands_the_page_a_fresh_visitor_key(tmp_path):
    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    old_key = board.visitor_key
    with web_demo_server(board, desk) as (visitor, _):
        res = visitor.post("/conversation/new")
    cookie = res.headers["Set-Cookie"]
    assert board.visitor_key != old_key
    assert cookie.startswith(f"visitor_key={board.visitor_key};")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie


def test_rep_changes_password_on_the_desk(tmp_path):
    board, desk = desk_board(tmp_path)
    auth = rep_auth_for_tests()
    with web_demo_server(board, desk, auth) as (visitor, rep):
        other = auth.login("rep1", TEST_PASSWORD)  # signed in elsewhere too
        with pytest.raises(urllib.error.HTTPError) as unsigned:
            visitor.post("/rep/password", {"current": TEST_PASSWORD, "new": "a-new-test-pass"})
        assert unsigned.value.code == 401
        with pytest.raises(urllib.error.HTTPError) as wrong:
            rep.post("/rep/password", {"current": "not-it", "new": "a-new-test-pass"})
        assert wrong.value.code == 400
        assert wrong.value.read() == b"The current password is wrong."

        ok = rep.post("/rep/password", {"current": TEST_PASSWORD, "new": "a-new-test-pass"})
        assert ok.status == 200
        assert rep.json("/rep/state") == []  # this session stays signed in
    assert not auth.check(other)  # the other one is signed out
    assert auth.login("rep1", TEST_PASSWORD) is None
    assert auth.login("rep1", "a-new-test-pass")


def test_one_call_room_serves_both_sides_and_only_to_them(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        rep.post(f"/rep/{ticket}/accept")

        rep_room = rep.get(f"/room/{ticket}").read().decode()
        visitor_room = visitor.get(f"/room/{ticket}?side=visitor").read().decode()
        assert 'const SIDE = "rep"' in rep_room and '"{{side}}"' not in rep_room
        assert 'const SIDE = "visitor"' in visitor_room
        assert 'id="bar"' in rep_room and 'id="bar"' in visitor_room  # mic level on both

        stranger = Client(visitor.base)
        with pytest.raises(urllib.error.HTTPError) as denied:
            stranger.get(f"/room/{ticket}?side=visitor")
        assert denied.value.code == 403  # another page's visitor key: no room
        with pytest.raises(urllib.error.HTTPError) as no_rep:
            stranger.get(f"/room/{ticket}")
        assert no_rep.value.code == 401  # no side asked for: the rep, who must be signed in
        with pytest.raises(urllib.error.HTTPError) as unknown:
            visitor.get("/room/DESK-000000000000?side=visitor")
        assert unknown.value.code == 404


def test_tunnel_host_reaches_the_visitor_page_only(tmp_path):
    import http.client

    board, desk = desk_board(tmp_path)
    tunnel = "demo-xyz.trycloudflare.com"
    server = web_demo.make_server(
        board, port=0, desk=desk, auth=rep_auth_for_tests(), public_host=tunnel
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def status(method, path, host=tunnel, origin=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        headers = {"Host": host, **({"Origin": origin} if origin else {})}
        conn.request(method, path, body=b"" if method == "POST" else None, headers=headers)
        code = conn.getresponse().status
        conn.close()
        return code

    try:
        assert status("GET", "/") == 200
        assert status("GET", "/state") == 200
        assert status("POST", "/conversation/end", origin=f"https://{tunnel}") in (200, 204)
        assert status("POST", "/conversation/end", origin="https://evil.example") == 403
        assert status("GET", "/rep") == 404
        assert status("GET", "/rep/state") == 404
        assert status("POST", "/rep/login", origin=f"https://{tunnel}") == 404
        assert status("GET", "/room/DESK-000000000000?side=visitor") == 404
        assert status("GET", "/call/DESK-000000000000/visitor") == 404
        assert status("GET", "/", host="other.trycloudflare.com") == 403
    finally:
        server.shutdown()
        server.server_close()


def test_new_conversation_takes_the_visitors_language(board):
    fresh_sessions(board)
    board.new_conversation("es")
    assert board.state.language == "es"
    assert board.snapshot()["language"] == "es"
    board.new_conversation()
    assert board.state.language == "en"


def test_conversation_new_route_reads_the_language(tmp_path):
    import http.client

    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    server = web_demo.make_server(board, port=0, desk=desk, auth=rep_auth_for_tests())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def post(body):
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("POST", "/conversation/new", body=body, headers={"Host": f"127.0.0.1:{port}"})
        code = conn.getresponse().status
        conn.close()
        return code

    try:
        assert post(json.dumps({"language": "es"}).encode()) == 200
        assert board.state.language == "es"
        assert post(b"") == 200
        assert board.state.language == "en"
        assert post(json.dumps({"language": "fr"}).encode()) == 400
        assert post(b"x" * 5000) == 400
    finally:
        server.shutdown()
        server.server_close()


def ask_for_human(board, desk):
    board.request_human()
    ticket_id = board.state.handoff_dispatch_id
    assert ticket_id in [t["id"] for t in desk.snapshot()]
    return ticket_id


def test_ending_the_conversation_closes_the_visitors_rep_ticket(tmp_path):
    board, desk = desk_board(tmp_path)
    ask_for_human(board, desk)
    board.end_conversation()
    assert desk.snapshot() == []


def test_next_visitor_closes_the_previous_visitors_rep_ticket(tmp_path):
    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    ask_for_human(board, desk)
    board.new_conversation()
    assert desk.snapshot() == []


def test_ending_a_conversation_without_a_rep_ticket_does_not_raise(tmp_path):
    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    board.end_conversation()
    board.new_conversation()
    assert desk.snapshot() == []


def test_ticket_already_closed_by_the_rep_does_not_break_ending(tmp_path):
    board, desk = desk_board(tmp_path)
    desk.close(ask_for_human(board, desk))
    board.end_conversation()
    assert desk.snapshot() == []


def raw_request(server, method, path, host=None, headers=None, body=None):
    import http.client

    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", host or f"127.0.0.1:{port}")
    for name, value in (headers or {}).items():
        conn.putheader(name, value)
    conn.endheaders(body)
    res = conn.getresponse()
    out = res.status, res.getheader("Set-Cookie"), res.read()
    conn.close()
    return out


@contextlib.contextmanager
def tunnel_server(board, desk, tunnel=None):
    server = web_demo.make_server(
        board, port=0, desk=desk, auth=rep_auth_for_tests(), public_host=tunnel
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_conversation_new_with_a_non_numeric_length_is_a_bad_request(tmp_path):
    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    with tunnel_server(board, desk) as server:
        status, _, _ = raw_request(
            server, "POST", "/conversation/new", headers={"Content-Length": "abc"}
        )
    assert status == 400


def test_visitor_cookie_is_secure_through_the_tunnel_only(tmp_path):
    board, desk = desk_board(tmp_path)
    fresh_sessions(board)
    tunnel = "demo-xyz.trycloudflare.com"
    with tunnel_server(board, desk, tunnel) as server:
        _, public, _ = raw_request(
            server, "POST", "/conversation/new", host=tunnel, headers={"Content-Length": "0"}
        )
        _, local, _ = raw_request(
            server, "POST", "/conversation/new", headers={"Content-Length": "0"}
        )
    assert "; Secure" in public and "HttpOnly" in public
    assert "Secure" not in local  # plain http on loopback: a Secure cookie would be dropped


def test_room_link_with_a_language_is_still_the_visitor_side(tmp_path):
    board, desk = desk_board(tmp_path)
    with web_demo_server(board, desk) as (visitor, rep):
        visitor.post("/human")
        ticket = rep.json("/rep/state")[0]["id"]
        rep.post(f"/rep/{ticket}/accept")
        room = visitor.get(f"/room/{ticket}?side=visitor&lang=es").read().decode()
        assert 'const SIDE = "visitor"' in room
        stranger = Client(visitor.base)
        with pytest.raises(urllib.error.HTTPError) as denied:
            stranger.get(f"/room/{ticket}?lang=es&side=visitor")
        assert denied.value.code == 403  # still the visitor side, still needs the key


def test_browser_mic_audio_queues_one_turn():
    state = SessionState(session_id="demo-abc12345")
    board = web_demo.Dashboard(state, StubHandoffTarget(), browser_mic=True)
    assert board.snapshot()["browser_mic"] is True

    board.submit_audio(np.full(8, 0.5, dtype=np.float32))

    assert board.snapshot()["status"] == "thinking"
    assert board.turns.get_nowait().tolist() == [0.5] * 8


def test_browser_mic_audio_is_refused_after_the_ai_left():
    board = web_demo.Dashboard(SessionState(session_id="demo-abc12345"), StubHandoffTarget())
    board.status = "handed_over"
    with pytest.raises(RuntimeError):
        board.submit_audio(np.zeros(8, dtype=np.float32))
    assert board.turns.empty()


def test_talk_audio_route_takes_raw_float32_pcm():
    board = web_demo.Dashboard(
        SessionState(session_id="demo-abc12345"), StubHandoffTarget(), browser_mic=True
    )
    with running(board) as base:

        def post(body: bytes) -> int:
            request = urllib.request.Request(base + "/talk/audio", data=body, method="POST")
            try:
                return urllib.request.urlopen(request).status
            except urllib.error.HTTPError as e:
                return e.code

        assert post(np.full(4, 0.25, dtype="<f4").tobytes()) == 200
        assert board.turns.get_nowait().tolist() == [0.25] * 4
        assert post(b"abc") == 400  # not whole float32 samples
        assert post(b"") == 400
        # Refused from the header alone, before any of the body is read.
        import http.client

        conn = http.client.HTTPConnection(urllib.parse.urlsplit(base).netloc)
        conn.putrequest("POST", "/talk/audio")
        conn.putheader("Content-Length", str((web_demo.MAX_TALK_SAMPLES + 1) * 4))
        conn.endheaders()
        assert conn.getresponse().status == 413
        conn.close()
        assert board.turns.empty()
