"""Render the staged demo folder (assets/demo): eight app screenshots and one 40 s slide video, all drawn from HTML
here, so the hero GIF shows real model output on inputs anyone can regenerate.

    python promo/make_demo.py        # needs Google Chrome and ffmpeg
"""
import subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "assets" / "demo"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BASE = "<style>body{margin:0;font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f6f6f4;color:#1d1d1f}" \
       ".c{padding:48px 64px}h1{font-size:44px;margin:0 0 24px}.card{background:#fff;border-radius:16px;padding:28px;" \
       "box-shadow:0 2px 10px #0001}.row{display:flex;gap:24px}.m{color:#6e6e73}</style>"


def bars(vals, labels, color="#2f6fdb", h=380):
    w = 90
    out = [f'<svg width="{len(vals) * (w + 40) + 60}" height="{h + 60}">']
    mx = max(vals)
    for i, (v, l) in enumerate(zip(vals, labels)):
        bh = v / mx * h
        x = 40 + i * (w + 40)
        out.append(f'<rect x="{x}" y="{h - bh + 10}" width="{w}" height="{bh}" fill="{color}" rx="6"/>'
                   f'<text x="{x + w / 2}" y="{h + 45}" font-size="24" text-anchor="middle">{l}</text>')
    return "".join(out) + "</svg>"


def line(vals, h=360, w=1100, color="#e0663a"):
    mx = max(vals)
    pts = " ".join(f"{40 + i * (w - 80) / (len(vals) - 1):.0f},{h - v / mx * (h - 40):.0f}" for i, v in enumerate(vals))
    return f'<svg width="{w}" height="{h + 20}"><polyline points="{pts}" fill="none" stroke="{color}" stroke-width="6"/></svg>'


SHOTS = {
    "pricing.png": BASE + '<div class="c"><h1>Choose your plan</h1><div class="row">' + "".join(
        f'<div class="card" style="flex:1"><h2>{n}</h2><div style="font-size:56px;font-weight:700">{p}</div>'
        f'<p class="m">per month</p><ul style="font-size:22px;line-height:1.8">{f}</ul>'
        f'<div style="background:#2f6fdb;color:#fff;padding:14px;border-radius:10px;text-align:center;font-size:22px">Get started</div></div>'
        for n, p, f in (("Free", "$0", "<li>1 project</li><li>Community support</li>"),
                        ("Pro", "$12", "<li>Unlimited projects</li><li>Email support</li><li>Custom domain</li>"),
                        ("Team", "$49", "<li>Everything in Pro</li><li>SSO</li><li>Admin roles</li>"))) + "</div></div>",
    "dashboard.png": BASE + '<div class="c"><h1>Monthly active users</h1><div class="card">' +
        line([12, 15, 14, 19, 23, 22, 28, 31, 30, 36, 41, 47]) +
        '<p class="m" style="font-size:22px">Jan – Dec · up 292% year over year</p></div></div>',
    "code.png": '<body style="margin:0;background:#1e1f24;color:#d7dae0;font:26px Menlo,monospace;padding:40px">'
        '<div style="color:#7f848e"># retry.py</div><pre style="margin:0">'
        '<span style="color:#c678dd">def</span> <span style="color:#61afef">retry</span>(fn, attempts=<span style="color:#d19a66">3</span>, delay=<span style="color:#d19a66">0.5</span>):\n'
        '    <span style="color:#c678dd">for</span> i <span style="color:#c678dd">in</span> range(attempts):\n'
        '        <span style="color:#c678dd">try</span>:\n            <span style="color:#c678dd">return</span> fn()\n'
        '        <span style="color:#c678dd">except</span> ConnectionError:\n            time.sleep(delay * <span style="color:#d19a66">2</span> ** i)\n'
        '    <span style="color:#c678dd">raise</span> TimeoutError(<span style="color:#98c379">"gave up"</span>)</pre></body>',
    "chat.png": BASE + '<div class="c" style="max-width:900px"><h1>Maya</h1>' + "".join(
        f'<div style="display:flex;justify-content:{"flex-end" if me else "flex-start"};margin:14px 0">'
        f'<div style="background:{"#2f6fdb" if me else "#e5e5ea"};color:{"#fff" if me else "#000"};padding:16px 22px;'
        f'border-radius:22px;font-size:26px;max-width:600px">{t}</div></div>'
        for me, t in ((0, "Dinner on Friday? The new ramen place opened"), (1, "Yes! 7:30 works for me"),
                      (0, "Booked a table for two 🍜"), (1, "See you there"))) + "</div>",
    "calendar.png": BASE + '<div class="c"><h1>Week of March 9</h1><div class="row">' + "".join(
        f'<div class="card" style="flex:1;min-height:520px"><b style="font-size:24px">{d}</b>' +
        "".join(f'<div style="background:{c};color:#fff;border-radius:8px;padding:10px;margin-top:14px;font-size:18px">{e}</div>' for e, c in ev) +
        "</div>" for d, ev in (("Mon", [("9:00 Standup", "#2f6fdb")]), ("Tue", [("14:00 Design review", "#8a4fd8")]),
                               ("Wed", [("9:00 Standup", "#2f6fdb"), ("16:00 Dentist", "#d0453a")]),
                               ("Thu", [("11:00 Interview", "#2a9d6b")]), ("Fri", [("18:00 Team dinner", "#e0912a")]))) + "</div></div>",
    "receipt.png": BASE + '<div class="c" style="width:520px;margin:auto"><div class="card" style="font:24px Menlo,monospace">'
        '<div style="text-align:center;font-weight:700">CORNER BAKERY</div><br>Sourdough loaf ..... 7.50<br>'
        'Croissant x2 ...... 8.40<br>Flat white x2 ...... 9.00<br>Cinnamon roll ..... 4.30<br><br>'
        '<b>TOTAL ............ 29.20</b><br><br><div class="m" style="text-align:center">Thank you!</div></div></div>',
    "login.png": BASE + '<div class="c" style="width:520px;margin:60px auto"><div class="card"><h1>Sign in</h1>'
        '<div style="border:1px solid #ccc;border-radius:10px;padding:16px;font-size:22px;margin-bottom:16px" class="m">Email</div>'
        '<div style="border:1px solid #ccc;border-radius:10px;padding:16px;font-size:22px;margin-bottom:24px" class="m">Password</div>'
        '<div style="background:#1d1d1f;color:#fff;padding:16px;border-radius:10px;text-align:center;font-size:22px">Continue</div></div></div>',
    "map.png": '<body style="margin:0;background:#e8efe4"><svg width="1440" height="900">'
        '<rect x="0" y="560" width="1440" height="340" fill="#a9d1f5"/>'
        '<path d="M120 200 C 400 260, 600 120, 900 300 S 1250 420, 1320 520" stroke="#ffffff" stroke-width="28" fill="none"/>'
        '<path d="M120 200 C 400 260, 600 120, 900 300 S 1250 420, 1320 520" stroke="#2f6fdb" stroke-width="12" fill="none"/>'
        '<circle cx="120" cy="200" r="20" fill="#2a9d6b"/><circle cx="1320" cy="520" r="20" fill="#d0453a"/>'
        '<rect x="40" y="40" width="560" height="110" rx="16" fill="#fff"/><text x="70" y="90" font-size="34" font-family="Helvetica">'
        'Directions to the airport</text><text x="70" y="130" font-size="26" fill="#6e6e73" font-family="Helvetica">'
        '24 min · 18.2 km via Harbor Rd</text></svg></body>',
}

SLIDES = [
    BASE + '<div class="c" style="padding-top:300px;text-align:center"><h1 style="font-size:80px">Quarterly review</h1><p class="m" style="font-size:36px">Q3 · Product team</p></div>',
    BASE + '<div class="c"><h1>Revenue by region</h1>' + bars([42, 31, 18, 9], ["NA", "EU", "APAC", "LATAM"]) + "</div>",
    BASE + '<div class="c"><h1>What we shipped</h1><ul style="font-size:40px;line-height:2">'
           "<li>Offline mode</li><li>Dark theme</li><li>Faster search</li></ul></div>",
    '<body style="margin:0;background:#1d1d1f;color:#fff;font-family:Helvetica;text-align:center;padding-top:330px">'
    '<div style="font-size:90px">Questions?</div></body>',
]


def shot(html: str, out: Path, size=(1440, 900)) -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.html"
        f.write_text("<meta charset='utf-8'>" + html)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={size[0]},{size[1]}",
                        f"--screenshot={out}", f.as_uri()], check=True, capture_output=True, timeout=60)


ROOT.mkdir(parents=True, exist_ok=True)
for name, html in SHOTS.items():
    shot(html, ROOT / name)
with tempfile.TemporaryDirectory() as d:
    for i, html in enumerate(SLIDES):
        shot(html, Path(d) / f"s{i}.png", (1280, 720))
    lst = Path(d) / "list.txt"
    lst.write_text("".join(f"file '{d}/s{i}.png'\nduration 10\n" for i in range(len(SLIDES))) + f"file '{d}/s{len(SLIDES) - 1}.png'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", "fps=30,format=yuv420p",
                    "-c:v", "libx264", "-crf", "30", str(ROOT / "quarterly-review.mp4")], check=True)
print(sorted(p.name for p in ROOT.iterdir()))
