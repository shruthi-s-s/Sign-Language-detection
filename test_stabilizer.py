from stabilizer import PredictionStabilizer


def test_stable_letter_commits_once():
    s = PredictionStabilizer(window_size=5, required_votes=4, cooldown_frames=2)
    assert [s.update("A") for _ in range(4)][-1] == "A"
    assert s.update("A") is None


def test_no_hand_resets_repeat_guard():
    s = PredictionStabilizer(window_size=3, required_votes=3, cooldown_frames=0)
    assert [s.update("B") for _ in range(3)][-1] == "B"
    s.update(None)
    assert [s.update("B") for _ in range(3)][-1] == "B"

