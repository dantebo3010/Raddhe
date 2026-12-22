"""Raddhe avatar dashboard on localhost. A demo with synthetic inventory only.

A drawn "AI Assistant" character whose mouth follows the loudness of the agent's voice, or,
with --photo, an AI-generated photo lip-synced by talkinghead. Push-to-talk (server mic, or the
browser's mic with --browser-mic), a transcript and a "Talk to a human" button.
Replies stay in memory; talkinghead needs short-lived temp files, deleted right away.
Handoffs ring a local sales-rep page at /rep (pipeline/rep_desk.py) instead of a CRM.
Closing the tab prints a structured summary (no transcript text) to this terminal, then deletes
the conversation. A page load also drops any conversation still held.

Run: .venv/bin/python -m pipeline.web_demo [--browser-mic | --input-device NAME] [--port 8765]
     [--photo avatar/assets/presenter.webp]
"""

from __future__ import annotations

import argparse
import hmac
import html
import io
import json
import os
import queue
import secrets
import tempfile
import threading
import traceback
import uuid
from collections.abc import Callable, Iterator
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import numpy as np
import sounddevice as sd
import soundfile as sf

from config.loader import load_model_config, load_tts_voice
from handoff.router import HandoffTarget, evaluate_handoff, qualification_summary
from pipeline.ollama_llm import make_ollama_generate
from pipeline.rep_auth import SESSION_COOKIE, RepAuth
from pipeline.rep_desk import RepDesk
from pipeline.voice_session import SpokenTurn, run_voice_session
from session.consent import ConsentGate
from session.state import LANGUAGES, SessionState
from stt import SAMPLE_RATE as MIC_RATE
from stt import transcribe
from tts import SAMPLE_RATE as SPEAKER_RATE

PAGE = Path(__file__).with_name("web_demo.html")
REP_PAGE = Path(__file__).with_name("rep_desk.html")
ROOM_PAGE = Path(__file__).with_name("call_room.html")  # one call page for both sides
LOGIN_PAGE = Path(__file__).with_name("rep_login.html")
LOGIN_NOTICES = {  # fixed text only: nothing the caller sends is echoed into the page
    "setup": "Sign-in isn't set up yet. On the server run: .venv/bin/python -m pipeline.rep_auth",
    "failed": "Wrong username or password.",
    "locked": "Too many tries. Wait a minute, then try again.",
}
MAX_LOGIN_BODY = 4_000
VISITOR_COOKIE = "visitor_key"
SHARE_SCOPE = ("transcript",)  # what the visitor agrees to: the rep may read the conversation
HUMAN_REQUESTED_TEXT = "A human sales representative has been requested."
AI_LEFT_TEXT = "The AI assistant has left. You're now connected to a sales rep."
SPANISH_TEXT = {  # the visitor's log, when they chose Spanish on the start card
    HUMAN_REQUESTED_TEXT: "Se ha solicitado un representante de ventas humano.",
    AI_LEFT_TEXT: "La asistente de IA se ha retirado. Ahora está con un representante de ventas.",
}
MAX_BODY = 64_000  # call-setup messages only; anything bigger is refused
MAX_TALK_SAMPLES = MIC_RATE * 60  # one push-to-talk turn; an orphaned capture stops here


class Dashboard:
    """Shared state between the voice loop thread and the HTTP handlers."""

    def __init__(
        self,
        state: SessionState,
        crm: HandoffTarget,
        input_device: str | None = None,
        render: Callable[[np.ndarray], bytes] | None = None,
        idle: bytes | None = None,
        new_session: Callable[[Iterator[np.ndarray], str], SessionState] | None = None,
        browser_mic: bool = False,
    ) -> None:
        self.state = state
        self.browser_mic = browser_mic  # the page records and posts audio (remote servers)
        self._new_session = new_session  # starts a voice loop on these turns; returns its state
        # Proves a request comes from this conversation's own page: its side of a rep call.
        self.visitor_key = secrets.token_urlsafe(32)
        self.render = render  # reply audio -> lip-synced mp4 bytes
        self.idle = idle  # silent looping mp4 shown between replies
        self.video: dict[int, bytes] = {}
        self.crm = crm
        self.input_device = input_device
        self.turns: queue.Queue[np.ndarray | None] = queue.Queue()
        self.audio: dict[int, bytes] = {}  # reply audio, in memory only
        self.status = "starting"
        self.mic_level = 0.0  # RMS of the latest input block, for the page's meter
        self._transcript: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stream: Any = None
        self._frames: list[np.ndarray] = []
        self._captured = 0
        self._pending = 0  # queued turns the voice loop has not taken yet

    def _check_can_talk(self) -> None:
        """Refuse a new turn once the loop died or the AI left; the caller holds the lock."""
        if self.status == "error":
            raise RuntimeError("voice loop stopped; restart the demo")
        if self.status == "handed_over":
            raise RuntimeError("the AI has left this conversation")

    def submit_audio(self, samples: np.ndarray) -> None:
        """One push-to-talk turn recorded by the browser (16 kHz mono float32)."""
        with self._lock:
            self._check_can_talk()
            self.turns.put(np.asarray(samples, dtype=np.float32))
            self._pending += 1
            self.status = "thinking"

    def start_talking(self) -> None:
        with self._lock:
            self._check_can_talk()
            self._close_stream()  # a fresh press never sends an orphaned capture
            self._frames, self._captured = [], 0
            try:
                self._stream = sd.InputStream(
                    device=self.input_device,
                    samplerate=MIC_RATE,
                    channels=1,
                    dtype="float32",
                    callback=self._on_audio,
                )
                self._stream.start()
            except Exception:
                self._close_stream()
                self.status = "mic_error"
                raise
            self.status = "listening"

    def _on_audio(self, data: np.ndarray, *_: Any) -> None:
        block = data[: MAX_TALK_SAMPLES - self._captured, 0].copy()
        self._frames.append(block)
        self._captured += len(block)
        self.mic_level = float(np.sqrt(np.mean(block**2))) if len(block) else 0.0
        if self._captured >= MAX_TALK_SAMPLES:
            self.mic_level = 0.0
            raise sd.CallbackStop  # cap reached: keep what was said, stop recording

    def _close_stream(self) -> Any:
        """Stop and drop the input stream, if any; the caller holds the lock."""
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        self.mic_level = 0.0
        return stream

    def stop_talking(self) -> None:
        with self._lock:
            if self._close_stream() is None or self.status == "error":
                return
            if self._frames:
                self.turns.put(np.concatenate(self._frames))
                self._pending += 1
                self.status = "thinking"
            else:
                self.status = "ready"

    def new_conversation(self, language: str = "en") -> None:
        """Forget the last visitor: end its loop, drop its transcript and media, start fresh."""
        if self._new_session is None:
            raise RuntimeError("no session factory")
        with self._lock:
            self._end_locked()
            self.status = "starting"
            self.state = self._new_session(self.audio_turns(), language)

    def end_conversation(self) -> None:
        """The tab closed: summarize the conversation, then delete it."""
        with self._lock:
            self._end_locked()
            self.status = "ended"
            # No new loop until the next page load; late output from the old one is dropped.
            self.state = SessionState(session_id="demo-00000000")

    def _end_locked(self) -> None:
        """Print the summary of a conversation that had a visitor, then drop it all."""
        visitor_turns = sum(m["role"] == "visitor" for m in self._transcript)
        if visitor_turns:
            print("Conversation summary:", json.dumps(self.summary(visitor_turns)), flush=True)
        self._close_stream()
        self._frames, self._captured, self._pending = [], 0, 0
        self.turns.put(None)  # ends the old loop; run_voice_session then scrubs its session
        self.turns = queue.Queue()
        self._transcript, self.audio, self.video = [], {}, {}
        self.visitor_key = secrets.token_urlsafe(32)  # the old page loses its side of any call
        self._close_rep_ticket()

    def _close_rep_ticket(self) -> None:
        """The visitor is gone: take their ticket off the rep desk so it stops ringing."""
        ticket_id = self.state.handoff_dispatch_id
        if ticket_id is None or not isinstance(self.crm, RepDesk):
            return
        try:
            self.crm.close(ticket_id)
        except KeyError:  # the rep already closed it
            pass

    def summary(self, visitor_turns: int) -> dict[str, Any]:
        return {
            "session_id": self.state.session_id,
            "visitor_turns": visitor_turns,
            "human_requested": self.state.human_handoff_requested,
            "handoff_ticket": self.state.handoff_dispatch_id,
            **qualification_summary(self.state),
        }

    def _stale(self, state: SessionState | None) -> bool:
        """True when output must be dropped: the AI has left, or the conversation was replaced."""
        return self.status == "handed_over" or (state is not None and state is not self.state)

    def hand_over(self, session_id: str) -> None:
        """A rep accepted this visitor: the AI stops listening and answering, and leaves."""
        with self._lock:
            if session_id != self.state.session_id or self.status in ("handed_over", "ended"):
                return  # that visitor already left, or the AI already did
            self._close_stream()
            self._frames, self._captured, self._pending = [], 0, 0
            self.turns.put(None)  # ends the voice loop; run_voice_session then scrubs its session
            self.turns = queue.Queue()
            self.status = "handed_over"
            self._transcript.append({"role": "system", "text": self._say(AI_LEFT_TEXT)})

    def fail(self) -> None:
        """The voice loop died: stop listening and stay in error until restart."""
        with self._lock:
            self._close_stream()
            self.status = "error"

    def audio_turns(self) -> Iterator[np.ndarray]:
        turns = self.turns  # bound now: a new conversation swaps in a fresh queue

        def drain() -> Iterator[np.ndarray]:
            while (turn := turns.get()) is not None:
                with self._lock:
                    if turns is self.turns:
                        self._pending -= 1
                yield turn
                # Resumed: the loop finished that turn. Still "thinking" means no reply came:
                # the transcript was empty, so tell the visitor instead of going silent.
                with self._lock:
                    if turns is self.turns and self.status == "thinking" and not self._pending:
                        self.status = "missed"

        return drain()

    def heard(self, text: str, state: SessionState | None = None) -> None:
        with self._lock:
            if self._stale(state):
                return
            self._transcript.append({"role": "visitor", "text": text})

    def add_reply(self, spoken: SpokenTurn, state: SessionState | None = None) -> None:
        wavs = []
        for _, audio in spoken.chunks:
            buf = io.BytesIO()
            sf.write(buf, audio, SPEAKER_RATE, format="WAV")
            wavs.append(buf.getvalue())
        with self._lock:
            if self._stale(state):
                return
            ids = []
            for wav in wavs:
                ids.append(len(self.audio))
                self.audio[ids[-1]] = wav
            entry: dict[str, Any] = {"role": "assistant", "text": spoken.text, "audio": ids}
            if self.render is not None:
                entry["video"] = []  # grows one clip per sentence; None means play that audio
            self._transcript.append(entry)
        # One clip per sentence, published as soon as it renders, so playback starts after the
        # first sentence. Rendering stays outside the lock so polling keeps answering.
        for _, audio in spoken.chunks if self.render is not None else []:
            if self._stale(state):
                return  # visitor left: stop rendering their reply
            try:
                clip = self.render(audio)
            except Exception:
                traceback.print_exc()  # this sentence falls back to its audio
                clip = None
            with self._lock:
                if self._stale(state):
                    return
                if clip is None:
                    entry["video"].append(None)
                else:
                    entry["video"].append(len(self.video))
                    self.video[entry["video"][-1]] = clip
        with self._lock:
            if (
                self.status in ("starting", "thinking")
                and self._stream is None
                and not self._pending
            ):
                self.status = "ready"

    def share_with_rep(self) -> None:
        """The visitor ticked "share with a sales rep": record timestamped consent (rule 4).

        From here on the session keeps the transcript, and a handoff ticket carries it.
        """
        with self._lock:
            self.state.record_consent(True, scope=SHARE_SCOPE, reason="visitor_shared_with_rep")

    def request_human(self) -> None:
        # shortcut: the voice thread checks the same session field without this lock, so a click
        # and a spoken request in the same instant could both send; lock both beyond the demo.
        with self._lock:
            if self.state.handoff_dispatch_id is not None:  # one ticket per session, any path
                return
            decision = evaluate_handoff(
                self.state,
                explicit_human_request=True,
                reason="visitor_requested_human",  # fixed code, never free text
                target=self.crm,
            )
            self.state.handoff_dispatch_id = decision.dispatch_id
            self._transcript.append({"role": "system", "text": self._say(HUMAN_REQUESTED_TEXT)})

    def _say(self, text: str) -> str:
        return SPANISH_TEXT.get(text, text) if self.state.language == "es" else text

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "language": self.state.language,
                "mic_level": self.mic_level,
                "browser_mic": self.browser_mic,
                "video": self.render is not None,
                # copy lists too: a reply's clip list keeps growing after this returns
                "transcript": [
                    {k: list(v) if isinstance(v, list) else v for k, v in m.items()}
                    for m in self._transcript
                ],
                "human_requested": self.state.human_handoff_requested,
                "shared_with_rep": self.state.consent_gate.is_scope_allowed("transcript"),
                "rep": (
                    self.crm.ticket_for(self.state.session_id)
                    if isinstance(self.crm, RepDesk)
                    else None
                ),
            }


def make_talkinghead(photo: str) -> tuple[Callable[[np.ndarray], bytes], bytes]:
    """Load talkinghead for one photo, offline only; return (render reply audio, idle clip)."""
    weights = Path.home() / ".cache" / "ampixa_talkinghead" / "weights"
    os.environ.setdefault("AMPIXA_TH_WEIGHTS", str(weights))  # fetched by scripts/setup_linux.sh
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # talkinghead switches onnxruntime to a global thread pool, after which Silero VAD's default
    # session fails ("use_per_session_threads must be false"). Load the VAD first: silence returns
    # before Whisper runs, and talkinghead then shares the pool that already exists.
    transcribe(np.zeros(MIC_RATE, dtype=np.float32))
    from ampixa_talkinghead import Avatar  # heavy; only loaded when --photo is given

    avatar = Avatar(photo)

    def to_bytes(make: Callable[[Path], Any]) -> bytes:
        with tempfile.TemporaryDirectory(prefix="avatar-") as tmp:
            out = Path(tmp) / "clip.mp4"
            make(out)
            return out.read_bytes()

    def render(audio: np.ndarray) -> bytes:
        def speak(out: Path) -> None:
            wav = out.with_suffix(".wav")
            sf.write(wav, audio, SPEAKER_RATE)
            avatar.speak(str(wav), str(out))

        return to_bytes(speak)

    return render, to_bytes(lambda out: avatar.idle(str(out), duration=6.0))


def rep_action(
    desk: RepDesk, board: Dashboard, *, ticket: str, verb: str
) -> Callable[[], object] | None:
    """The rep's button for one ticket, or None for an unknown verb (404)."""
    if verb == "done":
        return lambda: desk.close(ticket)
    if verb == "accept":
        return lambda: board.hand_over(desk.answer(ticket, "accepted"))
    if verb == "decline":
        return lambda: desk.answer(ticket, "declined")
    return None


def make_server(
    board: Dashboard,
    port: int = 8765,
    desk: RepDesk | None = None,
    auth: RepAuth | None = None,
    public_host: str | None = None,
) -> ThreadingHTTPServer:
    """Serve the dashboard (and, with a desk, the signed-in sales-rep page) on 127.0.0.1 only.

    public_host: a tunnel's hostname that may reach the visitor page only, over https.
    """
    if (desk is None) != (auth is None):
        raise ValueError("the rep desk is only served behind employee sign-in")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass  # keep request lines out of the terminal

        def _send(
            self,
            code: int,
            body: bytes,
            ctype: str = "text/plain",
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _redirect(self, where: str, cookie: str | None = None) -> None:
            headers = {"Location": where}
            if cookie is not None:
                headers["Set-Cookie"] = cookie
            self._send(303, b"", headers=headers)

        def _foreign(self) -> bool:
            # DNS rebinding: only our own loopback names, never a Host or Origin the caller picks.
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if public_host is not None and self.headers.get("Host") == public_host:
                # Through the tunnel: the visitor page only. Rep desk, sign-in and calls stay local.
                bad_origin = origin is not None and origin != f"https://{public_host}"
                path = self.path.partition("?")[0]
                staff = path.split("/")[1] in {"rep", "call", "room"} and path != "/rep/photo"
                if bad_origin or staff:
                    self._send(
                        403 if bad_origin else 404, b"forbidden" if bad_origin else b"not found"
                    )
                    return True
                return False
            bad_origin = origin is not None and origin not in {f"http://{h}" for h in hosts}
            if self.headers.get("Host") not in hosts or bad_origin:
                self._send(403, b"forbidden")
                return True
            return False

        def _talk_audio(self) -> None:
            """Raw little-endian float32 PCM at 16 kHz from the page's own microphone."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, b"bad request")
            if length > MAX_TALK_SAMPLES * 4:
                return self._send(413, b"too large")
            if length <= 0 or length % 4:
                return self._send(400, b"bad audio")
            samples = np.frombuffer(self.rfile.read(length), dtype="<f4")
            try:
                board.submit_audio(samples)
            except Exception:
                traceback.print_exc()
                return self._send(500, b"failed")
            self._send(200, b"ok")

        def _token(self) -> str | None:
            return self._cookie(SESSION_COOKIE)

        def _signed_in(self) -> bool:
            return auth is not None and auth.check(self._token())

        def _cookie(self, name: str) -> str | None:
            jar = SimpleCookie(self.headers.get("Cookie") or "")
            return jar[name].value if name in jar else None

        def _call_refusal(self, ticket: str, side: str) -> tuple[int, bytes] | None:
            """Who may use one side of a call: the signed-in rep, or this visitor's own page."""
            assert desk is not None
            if side == "rep":
                return None if self._signed_in() else (401, b"sign in")
            if side != "visitor":
                return 404, b"not found"
            key = self._cookie(VISITOR_COOKIE) or ""
            if not hmac.compare_digest(key.encode(), board.visitor_key.encode()):
                return 403, b"not this visitor's call"
            mine = desk.ticket_for(board.state.session_id)
            if mine is None or mine["id"] != ticket:
                return 404, b"not found"  # closed, or another visitor's ticket
            return None

        def _change_password(self) -> None:
            assert auth is not None
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_LOGIN_BODY:
                return self._send(413, b"too large")
            try:
                body = json.loads(self.rfile.read(length))
                current, new = str(body["current"]), str(body["new"])
            except (ValueError, KeyError, TypeError):
                return self._send(400, b"bad request")
            refusal = auth.change_password(self._token(), current, new)
            if refusal is None:
                return self._send(200, b"Password changed. Other signed-in sessions were ended.")
            code = 401 if refusal.startswith("Your session ended") else 400
            self._send(code, refusal.encode())

        def _login_page(self, query: str) -> None:
            assert auth is not None
            notice = ""
            if not auth.configured:
                notice = LOGIN_NOTICES["setup"]
            elif query in LOGIN_NOTICES:
                notice = LOGIN_NOTICES[query]
            page = LOGIN_PAGE.read_text().replace("{{notice}}", html.escape(notice))
            self._send(200, page.encode(), "text/html; charset=utf-8")

        def do_GET(self) -> None:
            if self._foreign():
                return
            path, _, query = self.path.partition("?")
            call = path.split("/")  # /call/<ticket>/<rep|visitor>: that side's waiting messages
            if desk is not None and len(call) == 4 and call[1] == "call":
                if refusal := self._call_refusal(call[2], call[3]):
                    return self._send(*refusal)
                try:
                    waiting = desk.receive(call[2], call[3])
                except (KeyError, ValueError):
                    return self._send(404, b"not found")  # ticket closed: the call is over
                return self._send(200, json.dumps(waiting).encode(), "application/json")
            if desk is not None and len(call) == 3 and call[1] == "room" and call[2]:
                # The shared call page. The customer's link says ?side=visitor; the rep's link has
                # no side. A signed-in rep's cookie can't decide it: both sides may share a browser.
                # Other parameters (lang=es) don't change the side.
                side = "visitor" if parse_qs(query).get("side") == ["visitor"] else "rep"
                if refusal := self._call_refusal(call[2], side):
                    return self._send(*refusal)
                page = ROOM_PAGE.read_text().replace("{{side}}", side)
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                snap = board.snapshot()
                if auth is not None and snap["status"] == "handed_over":
                    snap["rep_profile"] = {
                        "name": auth.display_name,
                        "photo": auth.photo_file() is not None,
                    }
                self._send(200, json.dumps(snap).encode(), "application/json")
            elif path.startswith("/audio/") and path[7:].isdigit() and int(path[7:]) in board.audio:
                self._send(200, board.audio[int(path[7:])], "audio/wav")
            elif path.startswith("/video/") and path[7:].isdigit() and int(path[7:]) in board.video:
                self._send(200, board.video[int(path[7:])], "video/mp4")
            elif path == "/idle" and board.idle is not None:
                self._send(200, board.idle, "video/mp4")
            elif path == "/rep" and auth is not None:
                if self._signed_in():
                    self._send(200, REP_PAGE.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._login_page(query)
            elif path == "/rep/state" and desk is not None:
                if not self._signed_in():
                    return self._send(401, b"sign in")
                self._send(200, json.dumps(desk.snapshot()).encode(), "application/json")
            elif path == "/rep/photo" and auth is not None and (photo := auth.photo_file()):
                # The visitor sees it once a rep has joined them; the signed-in rep any time.
                if board.status == "handed_over" or self._signed_in():
                    self._send(200, photo[0], photo[1])
                else:
                    self._send(404, b"not found")
            else:
                self._send(404, b"not found")

        def _form(self) -> dict[str, str] | None:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_LOGIN_BODY:
                return None
            fields = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            return {k: v[0] for k, v in fields.items()}

        def _sign_in(self) -> None:
            assert auth is not None
            form = self._form() or {}
            token = auth.login(form.get("username", ""), form.get("password", ""))
            if token is None:
                return self._redirect("/rep?" + ("locked" if auth.locked() else "failed"))
            cookie = f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"
            self._redirect("/rep", cookie)

        def _sign_out(self) -> None:
            assert auth is not None
            auth.logout(self._token())
            self._redirect(
                "/rep", f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"
            )

        def do_POST(self) -> None:
            if self._foreign():
                return
            if auth is not None and self.path == "/rep/login":
                return self._sign_in()
            if auth is not None and self.path == "/rep/logout":
                return self._sign_out()
            if auth is not None and self.path == "/rep/password":
                if not self._signed_in():
                    return self._send(401, b"sign in")
                return self._change_password()
            if self.path == "/conversation/new":
                # Optional {"language": "es"} from the start card; no body means English.
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._send(400, b"bad request")
                if not 0 <= length <= 1_000:
                    return self._send(400, b"bad request")
                try:
                    language = json.loads(self.rfile.read(length) or b"{}").get("language", "en")
                except (ValueError, AttributeError):
                    return self._send(400, b"bad request")
                if language not in LANGUAGES:
                    return self._send(400, b"unsupported language")
                try:
                    board.new_conversation(language)
                except Exception:
                    traceback.print_exc()
                    return self._send(500, b"failed")
                cookie = f"{VISITOR_COOKIE}={board.visitor_key}; Path=/; HttpOnly; SameSite=Strict"
                if public_host is not None and self.headers.get("Host") == public_host:
                    cookie += "; Secure"  # the tunnel is https; loopback is plain http
                return self._send(200, b"ok", headers={"Set-Cookie": cookie})
            if self.path == "/talk/audio":
                return self._talk_audio()
            actions = {
                "/talk/start": board.start_talking,
                "/talk/stop": board.stop_talking,
                "/conversation/end": board.end_conversation,
                "/human": board.request_human,
                "/consent/share": board.share_with_rep,
            }
            action = actions.get(self.path)
            parts = self.path.split("/")  # /rep/<ticket>/<verb>, /call/<ticket>/<sender side>
            rep_route = len(parts) == 4 and parts[1] == "rep"
            if action is None and desk is not None and rep_route and not self._signed_in():
                return self._send(401, b"sign in")
            if action is None and desk is not None and len(parts) == 4 and parts[1] == "rep":
                action = rep_action(desk, board, ticket=parts[2], verb=parts[3])
            if action is None and desk is not None and len(parts) == 4 and parts[1] == "call":
                if refusal := self._call_refusal(parts[2], parts[3]):
                    return self._send(*refusal)
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    return self._send(413, b"too large")
                try:
                    message = json.loads(self.rfile.read(length))
                except ValueError:
                    return self._send(400, b"bad json")
                action = lambda: desk.send(parts[2], parts[3], message)  # noqa: E731
            if action is None:
                return self._send(404, b"not found")
            try:
                action()
            except Exception:
                traceback.print_exc()
                return self._send(500, b"failed")  # the page rolls back its own state
            self._send(200, b"ok")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Local Ollama model (default from config).")
    # Meeting audio on Linux: device "pulse" with PULSE_SOURCE=meet_sink.monitor hears the call.
    parser.add_argument("--input-device", help="Audio input device name (default: system mic).")
    parser.add_argument(
        "--browser-mic",
        action="store_true",
        help="Record in the visitor's browser instead of a server mic (cloud GPU servers).",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--photo", help="Lip-sync this AI-generated photo (talkinghead).")
    parser.add_argument(
        "--public-host", help="Tunnel hostname allowed to reach the visitor page (not /rep)."
    )
    args = parser.parse_args(argv)

    print("RADDHE DEMO: synthetic inventory, local models only.")
    voice = load_tts_voice()
    model = args.model or load_model_config().default
    crm = RepDesk()  # stands in for the CRM until one is chosen; rings the /rep page
    llm = make_ollama_generate(model=model, handoff_target=crm)
    render, idle = None, None
    if args.photo:
        print("Loading lip-sync avatar…")
        render, idle = make_talkinghead(args.photo)

    def think(state: SessionState, text: str, feedback: str | None):
        if feedback is None:
            board.heard(text, state)
        return llm(state, text, feedback)

    def converse(state: SessionState, turns: Iterator[np.ndarray]) -> None:
        try:
            for spoken in run_voice_session(state, turns, think, voice=voice):
                board.add_reply(spoken, state)
        except Exception:
            traceback.print_exc()
            if not board._stale(state):
                board.fail()

    def new_session(turns: Iterator[np.ndarray], language: str = "en") -> SessionState:
        session_id = f"demo-{uuid.uuid4().hex[:8]}"
        gate = ConsentGate(session_id=session_id)
        state = SessionState(session_id=session_id, consent_gate=gate, language=language)
        threading.Thread(target=converse, args=(state, turns), daemon=True).start()
        return state

    # The page starts the first conversation on load; this placeholder never gets a voice loop.
    placeholder = SessionState(session_id="demo-00000000")
    board = Dashboard(
        placeholder,
        crm,
        args.input_device,
        render=render,
        idle=idle,
        new_session=new_session,
        browser_mic=args.browser_mic,
    )
    auth = RepAuth.from_env()
    if not auth.configured:
        print("Sales rep sign-in is not set up: run .venv/bin/python -m pipeline.rep_auth")
    server = make_server(board, args.port, desk=crm, auth=auth, public_host=args.public_host)
    print(f"Model: {model} | Voice: {voice}")
    print(f"Open http://127.0.0.1:{args.port} in Chrome, click Start. Ctrl+C to quit.")
    print(f"Sales rep page: http://127.0.0.1:{args.port}/rep")
    if args.public_host:
        print(f"Visitor page also at https://{args.public_host} (rep desk stays local).")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        board.turns.put(None)
        server.server_close()
    if open_tickets := crm.snapshot():
        print(f"Deleted {len(open_tickets)} open rep ticket(s) on exit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
