"""Static SVG figures for docs/paper.html. Colours are CSS variables so the page theme applies."""
import math

def T(x, y, s, cls="f-t", anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{s}</text>'

def box(x, y, w, h, title, sub, hot=False):
    st = ' style="stroke:var(--cool);stroke-width:1.5"' if hot else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" class="f-box"{st}/>'
            + T(x + 10, y + 19, title, "f-lbl") + T(x + 10, y + 33, sub, "f-sub"))

def curve(x1, y1, x2, y2, dash=False, arrow=True):
    m = (x1 + x2) / 2
    a = ' marker-end="url(#ar)"' if arrow else ""
    return f'<path d="M{x1} {y1} C{m} {y1} {m} {y2} {x2} {y2}" class="{"f-wd" if dash else "f-w"}"{a}/>'

DEFS = ('<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0 0 L8 4 L0 8 z" style="fill:var(--rail)"/></marker></defs>')

def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" xmlns="http://www.w3.org/2000/svg">'
            + DEFS + body + "</svg>")

# ── Figure 1: system overview ─────────────────────────────────────────
def fig_overview():
    b = []
    b.append('<rect x="186" y="40" width="190" height="150" rx="5" class="f-grp"/>')
    b.append(T(190, 32, "Agent A (sender) · GPU 1", "f-gl"))
    b.append(T(14, 32, "Committed inputs", "f-gl"))
    b.append(T(806, 18, "Readers of the ledger", "f-gl"))
    N = {
        "in": (14, 56, 150, 44, "Input tokens", "problem + prompt"),
        "lat": (200, 56, 162, 44, "Latent steps", "soft-token emission"),
        "kv": (200, 132, 162, 44, "kvlat strip", "remove problem-text span"),
        "sg": (406, 94, 150, 44, "Hash + sign", "BLAKE3 · Ed25519"),
        "lg": (596, 94, 160, 44, "Ledger", "append-only · per-sender chain"),
        "B": (806, 26, 186, 44, "Agent B (receiver)", "imports the KV payload"),
        "v": (806, 94, 186, 44, "nl_verify", "transport tier · no model"),
        "ax": (806, 162, 186, 44, "nl_audit, GPU 0", "exact tier · bit equality"),
        "at": (806, 230, 186, 44, "nl_audit, CPU", "tolerant tier · combined rule"),
    }
    def R(k): x, y, w, h, *_ = N[k]; return x + w, y + h / 2
    def L(k): x, y, w, h, *_ = N[k]; return x, y + h / 2
    b.append(curve(*R("in"), *L("lat")))
    xl = N["lat"][0] + N["lat"][2] / 2
    b.append(f'<path d="M{xl} {N["lat"][1]+44} L{xl} {N["kv"][1]}" class="f-w" marker-end="url(#ar)"/>')
    b.append(curve(*R("lat"), *L("sg")))
    b.append(curve(*R("kv"), *L("sg")))
    b.append(curve(*R("sg"), *L("lg")))
    for k in ("B", "v", "ax", "at"):
        b.append(curve(*R("lg"), *L(k)))
    # inputs over trusted path to auditors
    xi, yi = N["in"][0] + 75, N["in"][1] + 44
    for k in ("ax", "at"):
        x2, y2 = L(k)
        b.append(f'<path d="M{xi} {yi} C{xi} 300 {x2-140} 300 {x2} {y2}" class="f-wd" marker-end="url(#ar)"/>')
    b.append(T(330, 296, "inputs reach auditors over a trusted path; the ledger carries only their commitment", "f-sub"))
    for k, (x, y, w, h, t, s) in N.items():
        b.append(box(x, y, w, h, t, s, hot=k in ("ax", "at")))
    return svg(1000, 310, "".join(b), "System overview: sender, ledger, receiver, transport verifier and two replay auditors.")

# ── Figure 2: message layout ──────────────────────────────────────────
def fig_layout():
    TOTAL, HDR, TRN = 3_260_000, 512, 245_760
    X0, X1 = 20, 980; W = X1 - X0
    hw = max(4, HDR / TOTAL * W); tw = TRN / TOTAL * W; pw = W - hw - tw
    b = [T(X0, 18, "Whole message, to scale (3.26 MB, 40 latent steps, Qwen2.5-1.5B)", "f-gl")]
    y0, h0 = 26, 28
    b.append(f'<rect x="{X0}" y="{y0}" width="{hw:.1f}" height="{h0}" style="fill:var(--warm)"/>')
    b.append(f'<rect x="{X0+hw:.1f}" y="{y0}" width="{tw:.1f}" height="{h0}" style="fill:var(--cool);opacity:.55"/>')
    b.append(f'<rect x="{X0+hw+tw:.1f}" y="{y0}" width="{pw:.1f}" height="{h0}" style="fill:var(--spark);opacity:.25"/>')
    b.append(T(X0 + hw + tw / 2, y0 + h0 + 15, "transcript ≈ 0.25 MB", "f-cap", "middle"))
    b.append(T(X0 + hw + tw + pw / 2, y0 + h0 + 15, "payload: latent-step KV ≈ 3.0 MB", "f-cap", "middle"))
    y1, h1 = 112, 34
    b.append(f'<path d="M{X0} {y0+h0} L{X0} {y1} M{X0+hw:.1f} {y0+h0} L{X1} {y1}" class="f-wd"/>')
    b.append(T(X0, y1 - 8, "Header, 512 bytes, expanded", "f-gl"))
    F = [("fixed fields", 128, "r"), ("agent_id", 32, "c"), ("model_id", 32, "c"), ("prev_id", 32, "c"),
         ("input_commit", 32, "c"), ("transcript_hash", 32, "c"), ("payload_hash", 32, "c"),
         ("reserved", 128, "r"), ("sig", 64, "w")]
    x = X0; sc = W / HDR
    for i, (n, by, kind) in enumerate(F):
        w = by * sc
        col = {"r": "var(--rail)", "c": "var(--cool)", "w": "var(--warm)"}[kind]
        op = {"r": .5, "c": .45, "w": .85}[kind]
        b.append(f'<rect x="{x+1:.1f}" y="{y1}" width="{w-2:.1f}" height="{h1}" rx="2" style="fill:{col};opacity:{op}"/>')
        dy = 26 if (by == 32 and i % 2 == 0) else 0
        if dy:
            b.append(f'<line x1="{x+w/2:.1f}" y1="{y1+h1+3}" x2="{x+w/2:.1f}" y2="{y1+h1+dy+4}" style="stroke:var(--rule)"/>')
        b.append(T(x + w / 2, y1 + h1 + 15 + dy, n, "f-cap", "middle"))
        b.append(T(x + w / 2, y1 + h1 + 27 + dy, f"{by} B", "f-tk", "middle"))
        x += w
    return svg(1000, 212, "".join(b), "Message layout to scale with the 512-byte header expanded into fields.")

# ── Figure 3: teacher-forced replay ───────────────────────────────────
def fig_replay():
    b = []
    X = [150, 380, 610]
    b.append(T(14, 46, "Sender", "f-lbl"))
    b.append(T(14, 60, "(transcript)", "f-sub"))
    b.append(T(14, 150, "Auditor", "f-lbl"))
    b.append(T(14, 164, "(replay)", "f-sub"))
    for i, x in enumerate(X):
        t = ["t", "t+1", "t+2"][i]
        b.append(f'<rect x="{x}" y="28" width="150" height="40" rx="3" class="f-box"/>')
        b.append(T(x + 75, 53, f"emits x<tspan baseline-shift='sub' font-size='9'>{t}</tspan>", "f-lbl", "middle"))
        b.append(f'<rect x="{x}" y="130" width="150" height="40" rx="3" class="f-box"/>')
        b.append(T(x + 75, 147, f"model → logits", "f-lbl", "middle"))
        b.append(T(x + 75, 161, f"recompute x′<tspan baseline-shift='sub' font-size='8'>{t}</tspan>", "f-sub", "middle"))
        # compare
        b.append(f'<circle cx="{x+75}" cy="99" r="11" style="fill:var(--panel);stroke:var(--warm);stroke-width:1.4"/>')
        b.append(T(x + 75, 103, "≟", "f-lbl", "middle"))
        b.append(f'<path d="M{x+75} 68 L{x+75} 88" class="f-w" marker-end="url(#ar)"/>')
        b.append(f'<path d="M{x+75} 130 L{x+75} 110" class="f-w" marker-end="url(#ar)"/>')
        if i < 2:
            # teacher forcing: sender's x_t fed into auditor's next step
            b.append(f'<path d="M{x+150} 48 C{x+200} 48 {x+190} 150 {x+230} 150" class="f-w" style="stroke:var(--cool)" marker-end="url(#ar)"/>')
    b.append(T(X[0] + 160, 210, "teacher forcing: the auditor feeds the sender's committed x, not its own x′, into the next step", "f-cap"))
    b.append(T(780, 95, "per-step relative error", "f-cap"))
    b.append(T(780, 110, "‖x′ − x‖ / ‖x‖", "f-tk"))
    b.append(T(780, 136, "after the last step:", "f-cap"))
    b.append(T(780, 151, "rebuild KV payload, compare", "f-cap"))
    return svg(1000, 222, "".join(b), "Teacher-forced replay: at each step the auditor recomputes the emitted vector, compares, and feeds the sender's vector forward.")

# ── Figure 4: split-information task ──────────────────────────────────
def fig_split():
    rows = [("B alone (no message)", 2, 12, 6.1), ("kvlat 40", 2, 20, 7.4), ("kvlat 40, facts first", 6, 39, 7.8),
            ("kvlat 120", 11, 54, 9.7), ("kvlat 120, facts first", 13, 68, 10.5), ("kvlat 200", 16, 68, 13.2),
            ("text handoff", 21, 71, 15.3)]
    LX, A0, A1, F0, F1 = 14, 196, 470, 560, 900
    b = [T(A0, 16, "Accuracy (of 30)", "f-gl"), T(F0, 16, "Hidden facts in B's answer (of 78)", "f-gl")]
    for v in (0, 25, 50, 75, 100):
        xa = A0 + v / 100 * (A1 - A0); xf = F0 + v / 100 * (F1 - F0)
        for xx in (xa, xf):
            b.append(f'<line x1="{xx:.1f}" y1="24" x2="{xx:.1f}" y2="{30+len(rows)*30}" style="stroke:var(--rule)"/>')
            b.append(T(xx, 30 + len(rows) * 30 + 14, f"{v}%", "f-tk", "middle"))
    for i, (n, a, f, s) in enumerate(rows):
        y = 34 + i * 30
        strong = n in ("kvlat 200", "text handoff", "B alone (no message)")
        b.append(T(LX, y + 13, n, "f-lbl" if strong else "f-cap"))
        col = "var(--rail)" if n.startswith("B alone") else ("var(--warm)" if n.startswith("text") else "var(--cool)")
        wa = a / 30 * (A1 - A0); wf = f / 78 * (F1 - F0)
        b.append(f'<rect x="{A0}" y="{y}" width="{wa:.1f}" height="18" rx="2" style="fill:{col};opacity:.8"/>')
        b.append(T(A0 + wa + 6, y + 13, f"{a}/30", "f-tk"))
        b.append(f'<rect x="{F0}" y="{y}" width="{wf:.1f}" height="18" rx="2" style="fill:{col};opacity:.8"/>')
        b.append(T(F0 + wf + 6, y + 13, f"{f}/78", "f-tk"))
    return svg(1000, 34 + len(rows) * 30 + 24, "".join(b),
               "Split-information task: accuracy and hidden facts transferred for each configuration.")

# ── log-scale helpers ─────────────────────────────────────────────────
def logx(v, lo, hi, x0, x1):
    return x0 + (math.log10(v) - lo) / (hi - lo) * (x1 - x0)

# ── Figure 5: hidden states vs emission ───────────────────────────────
def fig_where():
    lo, hi, X0, X1 = -6, -1, 300, 960
    gx = lambda v: logx(v, lo, hi, X0, X1)
    b = []
    for e in range(lo, hi + 1):
        b.append(f'<line x1="{gx(10**e):.1f}" y1="22" x2="{gx(10**e):.1f}" y2="198" style="stroke:var(--rule)"/>')
        b.append(T(gx(10 ** e), 16, f"1e{e}", "f-tk", "middle"))
    rows = [("Hidden states h", "honest", 1.2e-4, 3.9e-4, "var(--ink3)"),
            ("", "liar (1% from step 10)", 1.2e-4, None, "var(--loss)"),
            ("Emitted vectors x", "honest", 1.0e-4, 1.7e-3, "var(--ink3)"),
            ("", "liar, tampered steps", 1e-2, None, "var(--loss)")]
    for i, (g, n, m, mx, c) in enumerate(rows):
        y = 50 + i * 40 + (14 if i >= 2 else 0)
        if g: b.append(T(14, y + 4, g, "f-lbl"))
        b.append(T(X0 - 12, y + 4, n, "f-cap", "end"))
        b.append(f'<line x1="{X0}" y1="{y}" x2="{X1}" y2="{y}" style="stroke:var(--rail)"/>')
        if mx:
            b.append(f'<line x1="{gx(m):.1f}" y1="{y}" x2="{gx(mx):.1f}" y2="{y}" style="stroke:{c};stroke-width:3;opacity:.45"/>')
            b.append(T(gx(mx), y + 17, f"max {mx:.1e}".replace("e-0", "e-"), "f-tk halo", "middle"))
        b.append(f'<circle cx="{gx(m):.1f}" cy="{y}" r="5.5" style="fill:{c}"/>')
        lbl = f"mean {m:.1e}".replace("e-0", "e-") if "liar, t" not in n else "≈ 1e-2"
        b.append(T(gx(m), y - 9, lbl, "f-tk halo", "middle"))
    b.append(T(14, 216, "GPU 1 → CPU replay, 10 problems × 40 steps. The liar's hidden states sit exactly on the honest ones; its emitted vectors are off by two orders of magnitude.", "f-sub"))
    return svg(1000, 226, "".join(b), "Relative error of hidden states and emitted vectors for honest and lying senders.")

# ── Figure 6: detection margins ───────────────────────────────────────
def fig_margins():
    lo, hi, X0, X1 = -6, -1, 230, 960
    gx = lambda v: logx(v, lo, hi, X0, X1)
    b = []
    for e in range(lo, hi + 1):
        b.append(f'<line x1="{gx(10**e):.1f}" y1="22" x2="{gx(10**e):.1f}" y2="236" style="stroke:var(--rule)"/>')
        b.append(T(gx(10 ** e), 16, f"1e{e}", "f-tk", "middle"))
    R = [("Emission, per-step test", 2.95e-3, 5e-3, 1e-2, "liar 0.5–1%"),
         ("Emission, median test", 8.8e-5, 2e-4, 5e-4, "liar 0.05%"),
         ("KV payload test", 3.4e-5, 1e-4, 5.99e-4, "liar 0.1%")]
    for i, (k, h, t, l, ll) in enumerate(R):
        y = 56 + i * 66
        b.append(T(14, y + 4, k, "f-lbl"))
        b.append(f'<line x1="{X0}" y1="{y}" x2="{X1}" y2="{y}" style="stroke:var(--rail)"/>')
        b.append(f'<rect x="{gx(h):.1f}" y="{y-7}" width="{gx(l)-gx(h):.1f}" height="14" style="fill:var(--cool);opacity:.13"/>')
        b.append(f'<line x1="{gx(t):.1f}" y1="{y-14}" x2="{gx(t):.1f}" y2="{y+14}" style="stroke:var(--warm);stroke-width:2"/>')
        b.append(T(gx(t), y - 19, f"threshold {t:.0e}".replace("e-0", "e-"), "f-tk halo", "middle", 'style="fill:var(--warm)"'))
        b.append(f'<circle cx="{gx(h):.1f}" cy="{y}" r="5" style="fill:var(--ink3)"/>')
        b.append(T(gx(h) + 4, y + 21, f"worst honest {h:.1e}".replace("e-0", "e-"), "f-tk halo", "end"))
        b.append(f'<circle cx="{gx(l):.1f}" cy="{y}" r="5" style="fill:var(--loss)"/>')
        b.append(T(gx(l) - 4, y + 21, ll, "f-tk halo", "start", 'style="fill:var(--loss)"'))
    y = 56 + 3 * 66
    b.append(T(14, y - 14, "Same backend, exact test", "f-lbl"))
    b.append(T(X0 + 4, y - 14, "honest error = 0 on 2,000/2,000 steps and 50/50 payloads: any change is caught", "f-cap halo"))
    return svg(1000, 252, "".join(b), "Worst honest error, threshold and smallest detected liar for each tolerant-tier test, log scale.")

# ── Figure 7: transport benchmark (Mac Pro, v0.2) ─────────────────────
def fig_transport():
    rows = [("Shared-memory ring (zero-copy)", 1.04, 5.50, 2.69, "var(--cool)"),
            ("Ledger file on tmpfs, tail-read", 0.81, 7.00, 4.16, "var(--rail)"),
            ("Pipe", 0.73, 6.96, 4.08, "var(--rail)"),
            ("Ledger file on disk", 0.72, 7.39, None, "var(--rail)")]
    LX, A0, A1, B0, B1 = 14, 250, 520, 610, 960
    b = [T(A0, 16, "Throughput, GB/s (signed and verified)", "f-gl"),
         T(B0, 16, "Median latency, ms: ready-to-sign → verified (bar) / received (tick)", "f-gl")]
    for v in (0, 0.25, 0.5, 0.75, 1.0, 1.25):
        x = A0 + v / 1.25 * (A1 - A0)
        b.append(f'<line x1="{x:.1f}" y1="24" x2="{x:.1f}" y2="{30+len(rows)*34}" style="stroke:var(--rule)"/>')
        b.append(T(x, 30 + len(rows) * 34 + 14, f"{v:g}", "f-tk", "middle"))
    for v in (0, 2, 4, 6, 8):
        x = B0 + v / 8 * (B1 - B0)
        b.append(f'<line x1="{x:.1f}" y1="24" x2="{x:.1f}" y2="{30+len(rows)*34}" style="stroke:var(--rule)"/>')
        b.append(T(x, 30 + len(rows) * 34 + 14, f"{v}", "f-tk", "middle"))
    for i, (n, gb, lat, lat_nv, col) in enumerate(rows):
        y = 34 + i * 34
        b.append(T(LX, y + 14, n, "f-lbl" if i == 0 else "f-cap"))
        wa = gb / 1.25 * (A1 - A0); wb = lat / 8 * (B1 - B0)
        b.append(f'<rect x="{A0}" y="{y}" width="{wa:.1f}" height="20" rx="2" style="fill:{col};opacity:.8"/>')
        b.append(T(A0 + wa + 6, y + 14, f"{gb:.2f}", "f-tk"))
        b.append(f'<rect x="{B0}" y="{y}" width="{wb:.1f}" height="20" rx="2" style="fill:{col};opacity:.8"/>')
        b.append(T(B0 + wb + 6, y + 14, f"{lat:.2f}", "f-tk"))
        if lat_nv:
            xn = B0 + lat_nv / 8 * (B1 - B0)
            b.append(f'<line x1="{xn:.1f}" y1="{y-3}" x2="{xn:.1f}" y2="{y+23}" style="stroke:var(--warm);stroke-width:2.5"/>')
    return svg(1000, 34 + len(rows) * 34 + 26, "".join(b),
               "Transport benchmark: throughput and median latency for the shared-memory ring, files and a pipe.")

# ── Figure 8: single-layer KV poisoning, caught out of 10 (Mac Pro, v0.3) ──
def fig_layer_grid():
    layers = [0, 5, 15, 27]; eps = ["0.05%", "0.08%", "0.15%", "0.3%"]
    panels = [("Whole-payload rule only", [[10,10,10,10],[0,0,0,0],[0,0,0,10],[0,0,0,0]]),
              ("Per-layer thresholds, 2× honest max", [[10,10,10,10],[10,10,10,10],[10,10,10,10],[4,10,10,10]]),
              ("Per-layer log-normal calibration (default)", [[10,10,10,10],[10,10,10,10],[10,10,10,10],[10,10,10,10]])]
    CW, CH, X0, Y0, GAP = 58, 30, 86, 46, 44
    PW = 4 * CW
    b = []
    for p, (title, grid) in enumerate(panels):
        px = X0 + p * (PW + GAP)
        b.append(T(px, 18, title, "f-gl"))
        for j, e in enumerate(eps):
            b.append(T(px + j * CW + CW / 2, Y0 - 8, e, "f-tk", "middle"))
        for i, L in enumerate(layers):
            if p == 0: b.append(T(X0 - 12, Y0 + i * CH + CH / 2 + 4, f"layer {L}", "f-cap", "end"))
            for j in range(4):
                v = grid[i][j]
                col = "var(--loss)" if v == 0 else ("var(--warm)" if v < 10 else "var(--ok)")
                op = 0.22 if v == 0 else (0.55 if v < 10 else 0.6)
                x, y = px + j * CW, Y0 + i * CH
                b.append(f'<rect x="{x+1}" y="{y+1}" width="{CW-2}" height="{CH-2}" rx="2" style="fill:{col};opacity:{op}"/>')
                b.append(T(x + CW / 2, y + CH / 2 + 4, f"{v}/10", "f-tk", "middle", 'style="fill:var(--ink)"'))
    b.append(T(X0, Y0 + 4 * CH + 22, "ε: relative size of the poisoning, applied to one layer only. Held-out honest messages: 0/20, 1/20 and 0/20 false alarms.", "f-sub"))
    return svg(1000, Y0 + 4 * CH + 34, "".join(b), "Detection of single-layer KV poisoning by layer and size under three KV rules.")
