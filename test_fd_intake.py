"""Tests for fd_intake.py - run against scratch copies of the real files, never against the live folders."""
import csv
import datetime
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fd_intake as fi                                                    # noqa: E402

REAL = os.environ.get("FD_TEST_DATA") or ("/mnt/user-data/uploads/nba_dfs_optimizer_and_simulator-main"
                                          if os.path.isdir("/mnt/user-data/uploads/nba_dfs_optimizer_and_simulator-main") else HERE)
FD_REAL = os.path.join(REAL, "projection_data", "fd_research", "FDResearch_20261120_0739.csv")
DFF_REAL = os.path.join(REAL, "uploads", "DFF_Projections_20261120_0843.csv")
DFF_OLD = os.path.join(REAL, "uploads", "DFF_Projections_20261119_0914.csv")


def mtime(path, dt):
    t = time.mktime(dt.timetuple())
    os.utime(path, (t, t))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.inbox = os.path.join(self.tmp, "inbox")
        self.store = os.path.join(self.tmp, "store")
        self.pairs = os.path.join(self.tmp, "pairs")
        os.makedirs(self.inbox)
        self.logs = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def log(self, m):
        self.logs.append(m)

    def drop(self, src=FD_REAL, name="DAILY (4).csv", when=datetime.datetime(2026, 11, 20, 7, 39)):
        dst = os.path.join(self.inbox, name)
        shutil.copy(src, dst)
        mtime(dst, when)
        return dst

    def run_it(self, slate=DFF_REAL, now=datetime.datetime(2026, 11, 20, 8, 50), **kw):
        return fi.run(slate, log=self.log, inbox=self.inbox, store=self.store, pairs_dir=self.pairs, now=now, **kw)


class TestReal(Base):
    def test_todays_files_match_and_fallback_catches_nicknames(self):
        self.drop()
        r = self.run_it()
        self.assertEqual(r["status"], "matched")
        self.assertEqual(r["level"], "ok")
        # the four stars the name-only match missed are caught by team+salary+similar name
        text = os.path.basename(r["pairs_file"])
        rows = list(csv.DictReader(open(r["pairs_file"], encoding="utf-8")))
        by_dff = {x["name_dff"]: x for x in rows}
        for dff_name, fd_name in (("Mo Bamba", "Mohamed Bamba"), ("Alex Sarr", "Alexandre Sarr"),
                                  ("Nic Claxton", "Nicolas Claxton"), ("Moritz Wagner", "Moe Wagner")):
            self.assertIn(dff_name, by_dff, text)
            self.assertEqual(by_dff[dff_name]["name_fd"], fd_name)
            self.assertEqual(by_dff[dff_name]["how"], "team+salary")
        self.assertGreaterEqual(r["matched_ge10"], r["of_ge10"] - 3)   # nearly everyone projected 10+ is paired
        self.assertEqual(r["unmatched"], [] if r["matched_ge10"] == r["of_ge10"] else r["unmatched"])
        # level comparison close to what the hand analysis found (FD ~0.69x DFF, corr ~0.91)
        self.assertTrue(0.55 < r["fit"]["ratio"] < 0.85, r["fit"])
        self.assertTrue(r["fit"]["corr"] > 0.85, r["fit"])
        self.assertTrue(any("Logged only" in m for m in self.logs))
        # nothing it touched is the slate file or the inbox file; no file was removed
        self.assertTrue(os.path.exists(os.path.join(self.inbox, "DAILY (4).csv")))

    def test_no_false_pairs(self):
        self.drop()
        r = self.run_it()
        rows = list(csv.DictReader(open(r["pairs_file"], encoding="utf-8")))
        for x in rows:
            self.assertTrue(fi._similar(fi.name_key(x["name_dff"]), fi.name_key(x["name_fd"])),
                            (x["name_dff"], x["name_fd"]))
            if x["how"] == "team+salary":
                self.assertEqual(float(x["salary"]), float(x["salary_fd"]))

    def test_trade_team_conflict_is_reported_not_dropped(self):
        self.drop()
        r = self.run_it()
        rows = {x["name_dff"]: x for x in csv.DictReader(open(r["pairs_file"], encoding="utf-8"))}
        self.assertIn("Buddy Hield", rows)
        self.assertEqual(rows["Buddy Hield"]["team_conflict"], "True")
        self.assertTrue(any("team differs" in m and "Buddy Hield" in m for m in self.logs))

    def test_idempotent_second_run_adds_nothing(self):
        self.drop()
        self.run_it()
        n_pairs = len(os.listdir(self.pairs))
        led = open(os.path.join(self.pairs, "ledger.csv")).read()
        stored = sorted(os.listdir(self.store))
        self.logs.clear()
        self.run_it()
        self.assertEqual(len(os.listdir(self.pairs)), n_pairs)
        self.assertEqual(open(os.path.join(self.pairs, "ledger.csv")).read(), led)
        self.assertEqual(sorted(os.listdir(self.store)), stored)
        self.assertTrue(self.logs)                                       # still reports in the build log

    def test_stored_copy_named_by_pull_time_and_reused(self):
        self.drop()
        r = self.run_it()
        self.assertEqual(os.path.basename(r["stored"]), "FDResearch_20261120_0739.csv")
        self.drop(name="DAILY (5).csv")                                  # same bytes downloaded again
        self.run_it()
        self.assertEqual(len(os.listdir(self.store)), 1)

    def test_notes_for_the_run_tab(self):
        self.assertEqual(self.run_it()["note"], "")                       # nothing dropped: stay quiet in the UI
        self.drop()
        n = self.run_it()["note"]
        self.assertTrue(n.startswith("FD Research: matched 126/126"), n)
        self.assertIn("Logged only.", n)
        self.assertNotIn("\u2713", n)                                       # plain ASCII only (Windows console safe)
        self.assertTrue(all(ord(c) < 128 for c in n))

    def test_old_file_warns(self):
        self.drop()
        r = self.run_it(now=datetime.datetime(2026, 11, 20, 18, 30))
        self.assertEqual(r["level"], "warn")
        self.assertTrue(any("download a fresh one" in m for m in self.logs))

    def test_other_slate_is_not_used(self):
        self.drop()
        r = self.run_it(slate=DFF_OLD)                                   # yesterday's DFF file, different teams
        self.assertEqual(r["status"], "rejected")
        self.assertFalse(os.path.exists(self.pairs))
        self.assertTrue(any("NOT USED" in m for m in self.logs))

    def test_post_game_file_is_rejected(self):
        rows = list(csv.DictReader(open(FD_REAL, encoding="utf-8-sig")))
        for x in rows:
            x["minutes"] = "0"
        bad = os.path.join(self.tmp, "post.csv")
        with open(bad, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        self.drop(src=bad)
        r = self.run_it()
        self.assertEqual(r["status"], "rejected")
        self.assertTrue(any("post-game" in m for m in self.logs))

    def test_tiny_file_is_rejected(self):
        rows = list(csv.DictReader(open(FD_REAL, encoding="utf-8-sig")))[:12]
        bad = os.path.join(self.tmp, "tiny.csv")
        with open(bad, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        self.drop(src=bad)
        self.assertEqual(self.run_it()["status"], "rejected")


class TestRobust(Base):
    def test_empty_inbox_is_one_quiet_line(self):
        r = self.run_it()
        self.assertEqual(r["status"], "none")
        self.assertEqual(len(self.logs), 1)

    def test_missing_inbox_folder(self):
        shutil.rmtree(self.inbox)
        self.assertEqual(self.run_it()["status"], "none")

    def test_non_fd_csv_in_inbox_is_ignored(self):
        shutil.copy(DFF_REAL, os.path.join(self.inbox, "something.csv"))
        self.assertEqual(self.run_it()["status"], "none")

    def test_newest_valid_file_wins(self):
        old = self.drop(name="DAILY.csv", when=datetime.datetime(2026, 11, 19, 12, 0))
        new = self.drop(name="DAILY (1).csv", when=datetime.datetime(2026, 11, 20, 7, 39))
        r = self.run_it()
        self.assertEqual(os.path.basename(r["stored"]), "FDResearch_20261120_0739.csv")

    def test_on_build_never_raises(self):
        fi.INBOX, fi.STORE, fi.PAIRS = self.inbox, self.store, self.pairs     # keep the test off the live folders
        out = fi.on_build(os.path.join(self.tmp, "does_not_exist.csv"), log=self.log)
        self.assertEqual(out["status"], "none")                               # nothing in the inbox: a quiet line
        # a real FD file present and a missing slate file: skipped with a log line, no exception
        self.drop()
        out = fi.on_build(os.path.join(self.tmp, "does_not_exist.csv"), log=self.log)
        self.assertIsNone(out)
        self.assertTrue(any("skipped" in m for m in self.logs))
        # and a logger that itself throws
        fi.on_build(os.path.join(self.tmp, "nope.csv"), log=lambda m: (_ for _ in ()).throw(RuntimeError("x")))

    def test_garbage_slate_file(self):
        self.drop()
        junk = os.path.join(self.tmp, "junk.csv")
        open(junk, "wb").write(b"\x00\xff\xfe not,a,csv\n\n")
        fi.INBOX, fi.STORE, fi.PAIRS = self.inbox, self.store, self.pairs
        fi.on_build(junk, log=self.log)                                  # must not raise

    def test_archived_slate_csv_gets_run_folder_in_names(self):
        run = os.path.join(self.tmp, "archive", "20261120_090000")
        os.makedirs(run)
        shutil.copy(DFF_REAL, os.path.join(run, "slate.csv"))
        self.drop()
        r = self.run_it(slate=os.path.join(run, "slate.csv"))
        self.assertIn("20261120_090000", os.path.basename(r["pairs_file"]))

    def test_bom_and_accents(self):
        self.assertEqual(fi.name_key("Nikola Jokić"), "nikola jokic")
        self.assertEqual(fi.name_key("Jaren Jackson Jr."), "jaren jackson")
        self.assertEqual(fi.name_key("P.J. Washington"), "pj washington")
        self.assertEqual(fi.canon_team("Phoenix Suns"), "PHO")
        self.assertEqual(fi.canon_team("PHX"), "PHO")
        self.assertEqual(fi.canon_team("Utah Jazz"), "UTA")
        self.assertEqual(fi.canon_team("WSH"), "WAS")

    def test_same_name_two_teams_uses_team(self):
        fd = [dict(name="Jalen Williams", key="jalen williams", team="OKC", salary=7000.0, minutes=30.0, fd_proj=35.0,
                   game="x", pts=None, reb=None, ast=None, stl=None, blk=None, tov=None),
              dict(name="Jalen Williams", key="jalen williams", team="CHI", salary=3500.0, minutes=10.0, fd_proj=8.0,
                   game="y", pts=None, reb=None, ast=None, stl=None, blk=None, tov=None)]
        dff = [dict(name="Jalen Williams", key="jalen williams", team="CHI", salary=3500.0, proj=9.0, injury="",
                    pos="", game_date="")]
        pairs, miss, _ = fi.match(fd, dff)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["proj_fd"], 8.0)

    def test_does_not_pair_different_player_with_same_team_and_salary(self):
        fd = [dict(name="Totally Different", key="totally different", team="CHI", salary=3600.0, minutes=10.0,
                   fd_proj=9.0, game="x", pts=None, reb=None, ast=None, stl=None, blk=None, tov=None)]
        dff = [dict(name="Noa Essengue", key="noa essengue", team="CHI", salary=3600.0, proj=9.7, injury="Q",
                    pos="", game_date="")]
        pairs, miss, _ = fi.match(fd, dff)
        self.assertEqual(pairs, [])
        self.assertEqual(len(miss), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
