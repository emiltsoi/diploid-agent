"""Activity mirror: non-Telegram chats mirror results to the observer chat."""

import threading
from types import SimpleNamespace

from diploid_agent.models import ChatResult
from diploid_agent.runtime.outbox import RuntimeOutbox


class _Recorder:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, chat_id, text, *, reply_to_message_id=None):
        self.sent.append((chat_id, text))


def _outbox(
    mirror: int | None, notifier: _Recorder, *, outbox_delivery: bool = False
) -> RuntimeOutbox:
    config = SimpleNamespace(
        harness=SimpleNamespace(
            notifications=SimpleNamespace(
                enabled=True,
                webhook_url=None,
                outbox_delivery=outbox_delivery,
                mesh_telegram_float=False,
                mirror_chat_id=mirror,
            ),
            telegram=SimpleNamespace(token="t"),
        )
    )
    return RuntimeOutbox(
        config=config,
        metrics=None,
        store={},
        lock=threading.RLock(),
        notifier_fn=lambda: notifier,
    )


def test_mesh_chat_mirrors_to_observer() -> None:
    rec = _Recorder()
    ob = _outbox(424242, rec)
    ob.emit_activity_mirror("mesh:peer", ChatResult(reply="pong"))
    assert rec.sent == [("424242", "[mesh:peer] pong")]


def test_telegram_origin_and_mirror_chat_not_mirrored() -> None:
    rec = _Recorder()
    ob = _outbox(424242, rec)
    ob.emit_activity_mirror("424242", ChatResult(reply="own turn"))
    ob.emit_activity_mirror("12345", ChatResult(reply="other tg chat"))
    assert rec.sent == []


def test_mirror_unset_is_silent() -> None:
    rec = _Recorder()
    ob = _outbox(None, rec)
    ob.emit_activity_mirror("mesh:peer", ChatResult(reply="pong"))
    assert rec.sent == []


def test_async_delivery_path_also_mirrors() -> None:
    rec = _Recorder()
    ob = _outbox(424242, rec)
    ob._deliver_chat_result("mesh:peer", ChatResult(reply="wake reply"))
    assert ("424242", "[mesh:peer] wake reply") in rec.sent


def test_outbox_delivery_path_mirrors_exactly_once() -> None:
    """notify=True + outbox_delivery: _deliver_chat_result mirrors internally;
    the process() gate skips the second emit — the queue holds exactly one
    mirror for the observer chat."""
    rec = _Recorder()
    ob = _outbox(424242, rec, outbox_delivery=True)
    ob._deliver_chat_result("mesh:peer", ChatResult(reply="wake reply"))
    popped = [(cid, r.reply) for cid, r in iter(lambda: ob.outbox_pop(return_chat_id=True), None)]
    assert popped == [
        ("424242", "[mesh:peer] wake reply"),
        ("mesh:peer", "wake reply"),
    ]


def test_notify_stream_update_does_not_hold_lock_during_edit() -> None:
    from types import SimpleNamespace

    from diploid_agent.turn.notifier import _NotifyStream

    lock_free_during_edit = []

    class _LockProbeNotifier:
        def send_placeholder(self, chat_id, text):
            return 10

        def edit_message(self, chat_id, msg_id, text):
            acquired = stream._lock.acquire(blocking=False)
            if acquired:
                stream._lock.release()
            lock_free_during_edit.append(acquired)
            return True

        def send(self, chat_id, text):
            return 11

    notifier = _LockProbeNotifier()
    ctrl = SimpleNamespace(runtime=SimpleNamespace(notifier=notifier))
    stream = _NotifyStream(ctrl, "chat-1", True, False, 0.0)
    stream._reply_id = 10
    stream._update({"message_text": "hello"})

    assert lock_free_during_edit == [True]


def test_notify_stream_finish_flushes_text_on_continuation() -> None:
    from types import SimpleNamespace

    from diploid_agent.turn.notifier import _NotifyStream

    edits: list[tuple[str, int, str]] = []

    class _EditNotifier:
        def edit_message(self, chat_id, msg_id, text):
            edits.append((chat_id, msg_id, text))
            return True

        def send(self, chat_id, text):
            return 99

    ctrl = SimpleNamespace(runtime=SimpleNamespace(notifier=_EditNotifier()))
    stream = _NotifyStream(ctrl, "chat-1", True, False, 0.0)
    stream._reply_id = 42
    result = stream.finish(ChatResult(reply="progress so far", continuation=True))

    assert result == [42]
    assert edits == [("chat-1", 42, "progress so far")]


def test_outbox_heartbeat_stop_prevents_enqueue_after_stop() -> None:
    from types import SimpleNamespace

    from diploid_agent.models import ActiveTurn
    from diploid_agent.turn.notifier import _OutboxHeartbeat

    enqueued: list[ChatResult] = []
    active = ActiveTurn("chat-1", "s1", "hi", 0.0)
    runtime = SimpleNamespace(
        _lock=threading.RLock(),
        _active_turns={"chat-1": active},
        _enqueue_outbox=lambda cid, res: enqueued.append(res),
    )
    hb = _OutboxHeartbeat(runtime, "chat-1", active, first_beat=0.05, beat_interval=0.05)
    hb.start()
    hb.stop()
    assert enqueued == []


def test_notify_stream_finish_empty_reply_edits_when_delete_missing() -> None:
    from types import SimpleNamespace

    from diploid_agent.turn.notifier import _NotifyStream

    edits: list[tuple[str, int, str]] = []

    class _EditOnlyNotifier:
        def edit_message(self, chat_id, msg_id, text):
            edits.append((chat_id, msg_id, text))
            return True

        def send(self, chat_id, text):
            return 99

    ctrl = SimpleNamespace(runtime=SimpleNamespace(notifier=_EditOnlyNotifier()))
    stream = _NotifyStream(ctrl, "chat-1", True, False, 0.0)
    stream._reply_id = 42
    result = stream.finish(ChatResult(reply=""))

    assert result == []
    assert edits == [("chat-1", 42, "_(no reply)_")]


def test_notify_stream_finish_empty_reply_prefers_delete() -> None:
    from types import SimpleNamespace

    from diploid_agent.turn.notifier import _NotifyStream

    deleted: list[tuple[str, int]] = []
    edits: list[tuple[str, int, str]] = []

    class _DeleteAndEditNotifier:
        def delete_message(self, chat_id, msg_id):
            deleted.append((chat_id, msg_id))
            return True

        def edit_message(self, chat_id, msg_id, text):
            edits.append((chat_id, msg_id, text))
            return True

        def send(self, chat_id, text):
            return 99

    ctrl = SimpleNamespace(runtime=SimpleNamespace(notifier=_DeleteAndEditNotifier()))
    stream = _NotifyStream(ctrl, "chat-1", True, False, 0.0)
    stream._reply_id = 42
    result = stream.finish(ChatResult(reply=""))

    assert result == []
    assert deleted == [("chat-1", 42)]
    assert edits == []
