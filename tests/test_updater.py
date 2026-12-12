from source2_tools.core.pipeline import updater as U


def test_a_version_is_asked_about_once_a_day():
    rel = {"version": "1.4.0"}
    assert U.should_prompt(rel, {}, now=1e6)
    asked = {"update_prompted": "1.4.0", "update_last_prompt": 1e6}
    assert not U.should_prompt(rel, asked, now=1e6 + 3600)
    assert U.should_prompt(rel, asked, now=1e6 + 25 * 3600)
    assert U.should_prompt({"version": "1.4.1"}, asked, now=1e6 + 60)    # a newer one asks at once
    assert U.should_prompt(rel, asked, now=1e6 - 60)                     # the clock was set back


def test_a_skipped_version_stays_quiet_unless_asked():
    rel = {"version": "1.4.0"}
    assert not U.wants(rel, {"update_skip": "1.4.0"})
    assert U.wants(rel, {"update_skip": "1.4.0"}, manual=True)
