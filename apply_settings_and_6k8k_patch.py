"""apply_settings_and_6k8k_patch.py - run once from the project folder:   python apply_settings_and_6k8k_patch.py

Makes two changes:
  1. web_app.py: un-hides the per-lineup minimum settings (the six "Min 10/20/30%+ Owned Players under/over $7K" rows
     and "Min $9K+ Players") by removing them from HIDDEN_SETTINGS.  They then show on the page again and keep the values
     you save (hidden settings are reset to defaults on load).  Everything else stays hidden.
  2. size_tables.py + web_app.py: adds a "$6K-8K (any ownership)" row to the Learning tab's "Ownership by slate size"
     table (same definition as the "Your avg $6K-8K players per lineup" setting: salary above $6,000 and under $8,000),
     shown in bold like the $9K+ and 5 most-owned rows.  The table rebuilds itself on the next load.

Safe: every edit is checked to match exactly once BEFORE anything is written; the originals are copied to backups\\ first.
Re-running after it has been applied does nothing.  Restart start_web_gpu.bat afterwards.
"""
import datetime as dt
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__)) if len(sys.argv) < 2 else sys.argv[1]
WA, ST = os.path.join(ROOT, "web_app.py"), os.path.join(ROOT, "size_tables.py")

HIDE_OLD = '''    "min_own10_low", "min_own20_low", "min_own30_low", "min_own10_high", "min_own20_high", "min_own30_high",
    "min_stars",
))'''
HIDE_NEW = '''))'''

JS_OLD = "const nine=m.bucket.startsWith('$9K')||m.bucket.startsWith('5 most');return"
JS_NEW = "const nine=m.bucket.startsWith('$9K')||m.bucket.startsWith('5 most')||m.bucket.startsWith('$6K');return"

BK_OLD = '''    out.append(("$9K+ (any ownership)", sal >= 9000))
'''
BK_NEW = '''    out.append(("$9K+ (any ownership)", sal >= 9000))
    # same definition as avg_targets.py "Players $6K-8K": priced above $6,000 and under $8,000
    out.append(("$6K-8K (any ownership)", (np.asarray(sal) > 6000) & (np.asarray(sal) < 8000)))
'''
SK_OLD = 'bn.startswith("5 most-owned")'
SK_NEW = 'bn.startswith(("5 most-owned", "$6K-8K"))'
VER_OLD, VER_NEW = "VERSION = 5 ", "VERSION = 6 "

EDITS = {
    WA: [(HIDE_OLD, HIDE_NEW, 1), (JS_OLD, JS_NEW, 1)],
    ST: [(BK_OLD, BK_NEW, 1), (SK_OLD, SK_NEW, None), (VER_OLD, VER_NEW, 1)],
}


def main():
    texts, plan = {}, {}
    for path, edits in EDITS.items():
        if not os.path.exists(path):
            print("missing file:", path)
            return 1
        with open(path, encoding="utf-8", newline="") as f:
            s = f.read()
        crlf = "\r\n" in s
        if crlf:
            s = s.replace("\r\n", "\n")
        todo = []
        for old, new, want in edits:
            n = s.count(old)
            if new in s and n == 0:
                print(f"already applied: {old.strip()[:50]!r}")
                continue
            if (want is not None and n != want) or (want is None and n < 1):
                print(f"STOP: expected {want if want is not None else '1+'} match(es) in {os.path.basename(path)} for\n  {old[:80]!r}\nbut found {n}. Nothing was changed.")
                return 1
            todo.append((old, new))
        texts[path], plan[path] = (s, crlf), todo
    if not any(plan.values()):
        print("nothing to do - already applied")
        return 0
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(ROOT, "backups"), exist_ok=True)
    for path, todo in plan.items():
        if not todo:
            continue
        shutil.copy2(path, os.path.join(ROOT, "backups", os.path.basename(path).replace(".py", f"_before_settings6k8k_{stamp}.py")))
        s, crlf = texts[path]
        for old, new in todo:
            s = s.replace(old, new)
        compile(s, path, "exec")                 # refuse to write a file that no longer parses
        if crlf:
            s = s.replace("\n", "\r\n")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(s)
        print(f"patched {os.path.basename(path)} ({len(todo)} edit(s)); backup saved in backups\\")
    print("Done. Restart start_web_gpu.bat. The 7 per-lineup minimum rows are back in Settings; the Learning table has the new row.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
