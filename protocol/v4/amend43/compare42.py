"""Amendment 4.3's check that it changes nothing without "amendment43": for 4.2's and 4.1's cases, the set that
make_synthetic.py writes and lcd_read.py's output, exit code included, equal 4.2's. Usage:
python -I compare42.py STAGE43 STAGE42, each a copy of protocol/v4 with that amendment's lcd_read.py and
make_synthetic.py in place (output: TEST_OUTPUT_compare42.txt)."""
import sys, importlib.util, tempfile, json, os
def mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m; sp.loader.exec_module(m); return m
O, S42 = sys.argv[1], sys.argv[2]
sys.path.insert(0, O)
r43 = mod("r43", f"{O}/lcd_read.py"); g43 = mod("g43", f"{O}/make_synthetic.py")
r42 = mod("r42", f"{S42}/lcd_read.py"); g42 = mod("g42", f"{S42}/make_synthetic.py")
cases = ["none", "hashes_differ", "lambda", "lambda42", "lambda42_after_listing", "lambda42_after_llama", "lambda42_early",
         "lambda42_refused", "lambda42_started", "lambda_disallowed", "lambda_early", "lambda_four_attempts",
         "lambda_no_hashes_before", "lambda_refused", "lambda_started", "lambda_unexported"]
bad = 0
for c in cases:
    t = [] if c == "none" else [(c,)]
    d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    s43 = g43.write_set(d1, 40, 400, tamper=t); s42 = g42.write_set(d2, 40, 400, tamper=t)
    same_set = open(f"{d1}/lcd_manifest.json").read() == open(f"{d2}/lcd_manifest.json").read() and s43["consts"] == s42["consts"]
    a = r43.main(s43["config"], consts=s43["consts"], git=False); b = r42.main(s43["config"], consts=s43["consts"], git=False)
    ok = same_set and a[0] == b[0] and a[2] == b[2]
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {c}: same set {same_set}, same output {a[0] == b[0]}, exit {a[2]}")
print("mismatches", bad)
