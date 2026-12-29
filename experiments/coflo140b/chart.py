"""chart.py OUT.png STEP2_LR3.json [STEP2_BMW27.json]: the error of the moved object's light, trained on one arrangement against trained on many placements, test by test (moved.py; factors kept as a build keeps them)."""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
INK, SOFT, GRID, ONE, MANY = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
NAMES = {"table 2 cm": "탁자 2 cm", "table 5 cm": "탁자 5 cm", "table 50 cm": "탁자 50 cm", "table turned 30 degrees": "탁자 30도 회전", "table 90 cm, outside": "탁자 90 cm (학습 범위 밖)", "sofa 5 cm": "소파 5 cm",
         "sofa 6 cm": "소파 6 cm", "sofa 7 cm": "소파 7 cm", "sofa 40 cm": "소파 40 cm", "vase 30 cm": "꽃병 30 cm", "picture 10 cm": "액자 10 cm", "plant 30 cm": "화분 30 cm",
         "one car 1 % of its length": "차 길이의 1 %", "one car 10 % of its length": "차 길이의 10 %", "one car turned 15 degrees": "차 15도 회전", "one car 25 % of its length, outside": "차 길이의 25 % (학습 범위 밖)"}
SCENES = dict(lr3="LR3", bmw27="BMW27")
number = lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}"


def main():
    out, *files = sys.argv[1:]
    data = [json.load(open(f, encoding="utf8")) for f in files]
    rows = [[n for n in NAMES if n in next(iter(d["generators"].values()))["tests"]] for d in data]
    head, line, foot, gap = 1.45, .40, .75, 1.0                         # inches
    tall = head + foot + line * sum(map(len, rows)) + gap * (len(data) - 1)
    fig = plt.figure(figsize=(11.5, tall))
    top = tall - head
    for d, names in zip(data, rows):
        high = line * len(names)
        ax = fig.add_axes([.225, (top - high) / tall, .575, high / tall])
        g = d["generators"]
        value = lambda label, n: 100 * g[label]["tests"][n]["error"]["kept"]["object"]
        one, many = next(k for k in g if "one arrangement" in k), [k for k in g if "many" in k]
        rest = lambda k: 100 * g[k]["tests"]["rest"]["error"]["all"]
        most = max(value(k, n) for k in (one, *many) for n in names)
        for i, n in enumerate(names):
            a, b = value(one, n), [value(k, n) for k in many]
            ax.plot([min(a, *b), max(a, *b)], [i, i], color="#d0d0d0", lw=2, zorder=1, solid_capstyle="round")
            ax.scatter(b, [i] * len(b), s=78, color=MANY, zorder=3, edgecolor="white", linewidth=1.5)
            ax.scatter([a], [i], s=78, color=ONE, zorder=4, edgecolor="white", linewidth=1.5)
            for x, t in ((1.09, number(a)), (1.265, " / ".join(number(v) for v in b))):
                ax.text(x, i, t, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=11, color=INK)
        for x, t, c in ((1.09, "하나", ONE), (1.265, "1,500개", MANY)):
            ax.text(x, -.95, t, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=11, color=INK, fontweight="bold")
            ax.plot([x - .045 - .018 * (len(t) > 3)], [-.95], transform=ax.get_yaxis_transform(), marker="o", ms=7, color=c, clip_on=False)
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names], fontsize=11.5)
        ax.set_ylim(len(names) - .45, -.55)
        ax.set_xlim(0, 1.05 * most)
        ax.tick_params(axis="x", length=0, labelcolor=SOFT, labelsize=10.5)
        ax.tick_params(axis="y", length=0, labelcolor=INK, pad=8)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(-.385, -.95, f"{SCENES[d['scene']]}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=14, color=INK, fontweight="bold")
        ax.text(-.385 + .13 * (1 + .55 * (len(SCENES[d["scene"]]) > 3)), -.95, f"옮기지 않았을 때 장면 전체의 오차: 하나 {number(rest(one))} %, 1,500개 {' / '.join(number(rest(k)) for k in many)} %", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=11, color=SOFT)
        top -= high + gap
    ax.set_xlabel("옮긴 물체가 내보내는 빛의 오차 (%, patch별, 정답은 light tracing)", fontsize=11, color=SOFT, labelpad=8)
    fig.text(.012, 1 - .32 / tall, "물체를 옮긴 뒤, generator가 만든 빛의 오차", ha="left", va="center", fontsize=16, color=INK, fontweight="bold")
    fig.text(.012, 1 - .66 / tall, "파랑: 배치 하나로 학습한 generator.  주황: 배치 1,500개로 학습한 generator (seed 둘). 오차는 작을수록 좋음.", ha="left", va="center", fontsize=11.5, color=SOFT)
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
