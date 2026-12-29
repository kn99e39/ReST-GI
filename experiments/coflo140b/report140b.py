"""report140b.py DATA OUT [--text]: the page of worklog 140B for the owner (Korean, as evaluation/140A/local_render): what the learned light of a moved object does in the pipeline of WL146 to 154, trained on one arrangement and
on many placements, with the patch partition before and after the moves. DATA: a folder with the results of moved.py, swap_inputs.py, pictures.py, partition.py (out/), the traced light (traced/) and the path-traced
pictures (refs/). Writes the figures (not with --text), index.html, index.pdf, numbers.json and manifest.json (sha256)."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
LABELS = {"one arrangement": "배치 하나로 학습", "many placements, seed 1": "배치 1,500개로 학습"}
MOVES = {"sofa 40 cm": "소파를 40 cm 앞으로", "sofa 7 cm": "소파를 7 cm 앞으로", "table 50 cm": "탁자를 50 cm 옆으로", "one car 1 % of its length": "차를 길이의 1 %", "one car 10 % of its length": "차를 길이의 10 %",
         "one car turned 15 degrees": "차를 15도 돌림"}
# boxes in shares of the picture: around the sofa and the table; around the headlight of the car that moves, before and after
SOFA, TABLE = ".08,.38,.72,.95", ".30,.62,.95,.99"


def run(script, *args):
    done = subprocess.run([PY, str(HERE / script), *map(str, args)], capture_output=True, text=True, encoding="utf8")
    if done.returncode:
        raise SystemExit(f"{script}: {done.stderr[-1500:]}")
    print(done.stdout.strip())


def print_pdf(html, pdf):
    edge, profile = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", Path(tempfile.mkdtemp(prefix="edge_140b_"))
    pdf.unlink(missing_ok=True)
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf.resolve()}", html.resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(120):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    shutil.rmtree(profile, ignore_errors=True)


STYLE = """body{margin:0 auto;padding:28px 24px 80px;max-width:1240px;background:#fff;color:#1b1b1b;font:16px/1.65 'Malgun Gothic','Segoe UI',sans-serif}
h1{font-size:25px;margin:0 0 8px}h2{font-size:20px;margin:46px 0 6px}p{margin:6px 0;max-width:62em}table{border-collapse:collapse;margin:12px 0;font-size:14.5px}th,td{border-bottom:1px solid #ddd;padding:5px 14px 5px 0;text-align:left}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}figure{margin:16px 0}img{max-width:100%;border:1px solid #ddd}figcaption{color:#666;font-size:14px;margin-top:4px}
@media print{figure,table{break-inside:avoid}h2{break-after:avoid}}"""


def table(head, rows):
    cell = lambda tag, k, v: f"<{tag}{' class=n' if k else ''}>{v}</{tag}>"
    return "<table><tr>" + "".join(cell("th", k, h) for k, h in enumerate(head)) + "</tr>" + "".join("<tr>" + "".join(cell("td", k, v) for k, v in enumerate(r)) + "</tr>" for r in rows) + "</table>"


def figure(name, caption):
    return f'<figure><img src="{name}" alt="{escape(caption)}"><figcaption>{caption}</figcaption></figure>'


def write(out, title, body, numbers, facts):
    (out / "index.html").write_text(f"<!doctype html><html lang=ko><meta charset=utf-8><title>{title}</title><style>{STYLE}</style><h1>{title}</h1>{body}</html>", encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(facts, files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf8")
    print("package written:", out)


FRONT = ".21,.30,.70,.80 .26,.31,.75,.81".split()                       # the front of the car that moves, before and after 10 % of its length
LAMP = ".45,.46,.63,.65 .50,.47,.68,.66".split()                        # its near headlight
LAMP_1 = ".45,.46,.63,.65 .455,.461,.635,.651".split()                  # .. after 1 %
ONE, MANY, MANY2, A140 = "one arrangement", "many placements, seed 1", "many placements, seed 2", "octaves, one arrangement"


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    load = lambda n: json.loads((data / "out" / f"{n}.json").read_text(encoding="utf8"))
    tests, pics, first, swap, parts = ({s: load(f"{n}_{s}") for s in ("lr3", "bmw27")} for n in ("step2", "pictures2", "step1b", "swap", "partition"))
    d = data / "out"
    figures = {
        "moved_object_light_error_one_arrangement_vs_1500_placements.png": ("chart.py", ["{o}", d / "step2_lr3.json", d / "step2_bmw27.json"]),
        "living_room_sofa_40cm_before_and_after_rendering_and_patch_partition.png": ("before_after.py", ["{o}", "LR3: 소파를 40 cm 앞으로 옮기기 전과 후 (배치 1,500개로 학습한 generator, 154 경로)", d / "partition_lr3.npz", d / "pictures2_lr3", data / "refs", d / "pictures2_lr3.json", "lr3", "sofa 40 cm", MANY]),
        "living_room_table_50cm_before_and_after_rendering_and_patch_partition.png": ("before_after.py", ["{o}", "LR3: 탁자를 50 cm 옆으로 옮기기 전과 후 (배치 1,500개로 학습한 generator, 154 경로)", d / "partition_lr3.npz", d / "pictures2_lr3", data / "refs", d / "pictures2_lr3.json", "lr3", "table 50 cm", MANY]),
        "living_room_sofa_40cm_light_sent_by_patches_traced_vs_generators.png": ("light_figure.py", ["{o}", "LR3: 소파를 40 cm 옮긴 뒤, generator가 patch마다 내보내는 빛", d / "partition_lr3.npz", f"{data / 'traced/lr3.npz'},{data / 'traced/lr3_more.npz'}", "sofa 40 cm", SOFA,
                                                                                                  f"배치 하나로 학습={d / 'step2_lr3.npz'}:{ONE}", f"배치 1,500개로 학습={d / 'step2_lr3.npz'}:{MANY}"]),
        "living_room_sofa_40cm_rendered_picture_one_arrangement_vs_1500_placements.png": ("render_figure.py", ["{o}", "LR3: 소파를 40 cm 옮긴 화면", d / "pictures2_lr3", data / "refs", d / "pictures2_lr3.json", "lr3", "sofa 40 cm", SOFA, 10, f"배치 하나로 학습={ONE}", f"배치 1,500개로 학습={MANY}"]),
        "car_10_percent_before_and_after_rendering_and_patch_partition.png": ("before_after.py", ["{o}", "BMW27: 차 한 대를 길이의 10 % 옮기기 전과 후 (배치 1,500개로 학습한 generator, 154 경로)", d / "partition_bmw27.npz", d / "pictures2_bmw27", data / "refs", d / "pictures2_bmw27.json", "bmw27", "one car 10 % of its length", MANY]),
        "car_10_percent_front_before_and_after_rendering_and_patch_partition.png": ("before_after.py", ["{o}", "BMW27: 옮긴 차의 앞부분, 길이의 10 % 옮기기 전과 후", d / "partition_bmw27.npz", d / "pictures2_bmw27", data / "refs", d / "pictures2_bmw27.json", "bmw27", "one car 10 % of its length", MANY, *FRONT]),
        "car_turned_15_degrees_before_and_after_rendering_and_patch_partition.png": ("before_after.py", ["{o}", "BMW27: 차 한 대를 15도 돌리기 전과 후 (배치 1,500개로 학습한 generator, 154 경로)", d / "partition_bmw27.npz", d / "pictures2_bmw27", data / "refs", d / "pictures2_bmw27.json", "bmw27", "one car turned 15 degrees", MANY]),
        "car_1_percent_headlight_light_sent_by_patches_traced_vs_generators.png": ("light_figure.py", ["{o}", "BMW27: 차를 길이의 1 % 옮긴 뒤, 헤드라이트의 patch가 내보내는 빛", d / "partition_bmw27.npz", f"{data / 'traced/bmw27.npz'},{data / 'traced/bmw27_more.npz'}", "one car 1 % of its length", LAMP_1[1],
                                                                                                       f"140A의 generator={d / 'step1b_bmw27.npz'}:{A140}", f"배치 하나로 학습={d / 'step2_bmw27.npz'}:{ONE}", f"배치 1,500개로 학습={d / 'step2_bmw27.npz'}:{MANY}"]),
        "car_10_percent_headlight_light_sent_by_patches_traced_vs_generators.png": ("light_figure.py", ["{o}", "BMW27: 차를 길이의 10 % 옮긴 뒤, 헤드라이트의 patch가 내보내는 빛", d / "partition_bmw27.npz", f"{data / 'traced/bmw27.npz'},{data / 'traced/bmw27_more.npz'}", "one car 10 % of its length", LAMP[1],
                                                                                                        f"140A의 generator={d / 'step1b_bmw27.npz'}:{A140}", f"배치 하나로 학습={d / 'step2_bmw27.npz'}:{ONE}", f"배치 1,500개로 학습={d / 'step2_bmw27.npz'}:{MANY}"]),
        "car_10_percent_rendered_picture_one_arrangement_vs_1500_placements.png": ("render_figure.py", ["{o}", "BMW27: 차를 길이의 10 % 옮긴 화면", d / "pictures2_bmw27", data / "refs", d / "pictures2_bmw27.json", "bmw27", "one car 10 % of its length", LAMP[1], 10, f"배치 하나로 학습={ONE}", f"배치 1,500개로 학습={MANY}"]),
    }
    for name, (script, args) in ({} if "--text" in sys.argv else figures).items():
        run(script, *[out / name if a == "{o}" else a for a in args])
    texts(out, tests, pics, first, swap, parts)


def texts(out, tests, pics, first, swap, parts):
    pc = lambda v: f"{100 * v:.1f}" if v < .0995 else f"{100 * v:.0f}"
    error = lambda s, g, n, arm="kept", of="object": tests[s]["generators"][g]["tests"][n]["error"][arm][of]
    rest = lambda s, g: tests[s]["generators"][g]["tests"]["rest"]["error"]["all"]
    old = lambda s, n: first[s]["generators"][A140]["tests"][n]["error"]["kept"]["object"]
    screen = lambda s, g, n: next(r["error"] for r in pics[s]["rows"] if r["view"] == n and r["generator"] == g)
    renewed = lambda s, g, n: (lambda t: 100 * t["renewed"]["object"] / t["patches"]["object"])(tests[s]["generators"][g]["tests"][n])
    pair = lambda f, s, n: f"{pc(f(s, MANY, n))} / {pc(f(s, MANY2, n))}"
    names = {"lr3": ["sofa 5 cm", "sofa 7 cm", "sofa 40 cm", "table 50 cm"], "bmw27": ["one car 1 % of its length", "one car 10 % of its length", "one car turned 15 degrees"]}
    say = {"sofa 5 cm": "LR3 소파 5 cm", "sofa 7 cm": "LR3 소파 7 cm", "sofa 40 cm": "LR3 소파 40 cm", "table 50 cm": "LR3 탁자 50 cm", "one car 1 % of its length": "BMW27 차 길이의 1 %", "one car 10 % of its length": "BMW27 차 길이의 10 %", "one car turned 15 degrees": "BMW27 차 15도 회전"}
    main = table(["옮긴 물체의 빛 오차 (%)", "140A의 generator", "배치 하나", "배치 1,500개 (seed 1 / 2)"], [[say[n], pc(old(s, n)), pc(error(s, ONE, n)), pair(error, s, n)] for s in names for n in names[s]]
                 + [[f"{s_} 옮기지 않음, 장면 전체", pc(first[s]["generators"][A140]["tests"]["rest"]["error"]["all"]), pc(rest(s, ONE)), f"{pc(rest(s, MANY))} / {pc(rest(s, MANY2))}"] for s, s_ in (("lr3", "LR3"), ("bmw27", "BMW27"))])
    screens = table(["화면 오차 (%)", "배치 하나", "배치 1,500개", "generator 없이"], [[say[n], pc(screen(s, ONE, n)), pc(screen(s, MANY, n)), pc(screen(s, "none", n))] for s in names for n in names[s] if any(r["view"] == n for r in pics[s]["rows"])])
    reuse = table(["옮긴 물체에서 다시 만든 c, a (%)", "배치 하나", "배치 1,500개 (seed 1 / 2)"], [[say[n], f"{renewed(s, ONE, n):.1f}", f"{renewed(s, MANY, n):.1f} / {renewed(s, MANY2, n):.1f}"] for s in names for n in names[s]])
    rows = lambda s: swap[s]["generators"][A140]
    swaps = table(["140A의 generator, 아무것도 옮기지 않음 (%)", "LR3", "BMW27"], [[t, pc(rows("lr3")[k]), pc(rows("bmw27")[k])] for t, k in (("입력이 모두 140A의 것", "all of 140A"), ("form factor만 154 경로의 것", "of 140A, but F of the fast path"),
                                                                                                                                   ("광원 빛만 154 경로의 것", "of 140A, but moments of the fast path"), ("모두 154 경로의 것", "all of the fast path"))])
    F = lambda n, t: figure(n, t)
    same = lambda s: min(v["points_with_the_patch_they_had"] for v in parts[s].values())
    body = f"""<p>질문: 140A에서 본 "물체를 옮기면 그 물체의 빛이 틀리는" 현상이 WL154까지 온 CoFLO에서도 일어나는가. LR3와 BMW27을 154 경로에 올려 확인했고, Dining Room처럼 여러 배치로 학습하면 사라지는지도 보았다. 2026-12-29, LabServer69. 자세한 기록은 worklog 140B.</p>
<p>이 페이지의 그림과 숫자는 모두 commit a124b8bb의 코드로 얻었다. 그 뒤 WL154A가 LR3의 어두운 띠의 원인을 찾아 고쳤다(3b677cb2). 고친 코드에서는 닫힌 mesh가 일부를 덮은 patch의 form factor가 여기서 학습할 때와 다르다. 고친 코드(25c5a0fe)에서 이 페이지의 generator(배치 1,500개, seed 1)를 다시 재면 정지 상태의 patch별 오차가 LR3 2.2 → 10.0 %, BMW27 6.0 → 28.9 %로 커진다. 그 코드에서 쓰려면 다시 학습해야 한다. LR3 그림 전체의 오차는 7.0 → 5.0 %로 줄었다(worklog 140B, 5.8).</p>
<h2>결과</h2><p>154 경로에서도 일어난다. 원인은 경로가 아니라 학습에 쓴 배치 수다. 배치 하나로 학습한 generator와 배치 1,500개로 학습한 generator는 입력과 설정이 같고 배치 수만 다르다.</p>{main}
{F("moved_object_light_error_one_arrangement_vs_1500_placements.png", "옮긴 물체가 내보내는 빛의 오차. patch별 빛을 light tracing과 비교했고, 정답의 noise는 뺐다.")}
<h2>LR3: 옮기기 전과 후</h2>{F("living_room_sofa_40cm_before_and_after_rendering_and_patch_partition.png", "소파 40 cm. 벽 아래와 선반, 액자 둘레의 어두운 띠는 generator와 상관없이 154 경로에서 생긴다.")}{F("living_room_table_50cm_before_and_after_rendering_and_patch_partition.png", "탁자 50 cm.")}
{F("living_room_sofa_40cm_light_sent_by_patches_traced_vs_generators.png", "generator의 출력 자체. 화면에는 이 빛이 한 번 더 반사된 뒤에 나타난다.")}{F("living_room_sofa_40cm_rendered_picture_one_arrangement_vs_1500_placements.png", "화면에서는 두 generator의 차이가 작고, 남은 오차의 대부분은 둘에 공통이다.")}
<h2>BMW27: 옮기기 전과 후</h2>{F("car_10_percent_before_and_after_rendering_and_patch_partition.png", "차 한 대를 길이의 10 % 옮김. 바닥의 작은 흰 점은 generator를 빼도 똑같이 나온다. 거울 같은 부품을 거쳐 바닥에 닿는 직접광에서 생긴다.")}{F("car_10_percent_front_before_and_after_rendering_and_patch_partition.png", "같은 이동, 차의 앞부분.")}{F("car_turned_15_degrees_before_and_after_rendering_and_patch_partition.png", "차 한 대를 15도 돌림.")}
{F("car_1_percent_headlight_light_sent_by_patches_traced_vs_generators.png", "길이의 1 %만 옮긴 뒤 헤드라이트. 이 장면에서 generator가 맡는 빛의 대부분이 헤드라이트 안쪽에 있다.")}{F("car_10_percent_headlight_light_sent_by_patches_traced_vs_generators.png", "길이의 10 % 옮긴 뒤 헤드라이트.")}{F("car_10_percent_rendered_picture_one_arrangement_vs_1500_placements.png", "화면 비교. generator의 빛은 이 화면의 0.1 %라 두 결과가 거의 같다. 차 앞 바닥의 파란 자국(붉은 반사가 모자람)도 둘에 공통이다.")}
<h2>화면 오차</h2>{screens}<p>640 x 360, 첫 교차점에서 읽는 방식, 8 x 8 화소 평균, noise를 뺀 값.</p>
<h2>Patch Partition</h2><p>물체를 옮겨도 patch의 수(LR3 {tests['lr3']['renderer']['patches']:,}, BMW27 {tests['bmw27']['renderer']['patches']:,})와 면적은 바뀌지 않는다. 옮긴 patch마다 점 16개를 물체와 함께 옮긴 뒤 다시 물었을 때, 옮기기 전과 같은 patch로 나온 비율은 LR3 {100 * same("lr3"):.3f} %, BMW27 {100 * same("bmw27"):.3f} %다.
BMW27은 메모리를 줄이려고 유광 patch 중 작은 {pics['bmw27']['renderer']['flat'] - 4799:,}개가 방향 없이 빛의 양만 갖는 설정(small=0.04)으로 돌았다. patch의 모양과 수는 그대로다.</p>
<h2>Global Factor 재사용</h2>{reuse}
<h2>140A의 generator가 BMW27에서 옮기기 전부터 틀리는 이유</h2>{swaps}<p>140A는 form factor를 ray로 구했고 154 경로는 링크에서 구한다. 배치 하나, form factor 한 벌로 학습한 generator는 다른 form factor를 받으면 틀린다.</p>"""
    facts = dict(batch="WL140B (provisional number): moved objects in the pipeline of WL146 to 154, and training on many placements", worklog="docs/worklogs/140B_WORKLOG_MOVED_OBJECTS_IN_THE_FAST_PATH_AND_TRAINING_ON_MANY_PLACEMENTS.md", date="2026-12-29",
                 machine="LabServer69, RTX 3090", code="canonical a124b8bb with the uncommitted files of worklog 140A on top; experiments/coflo140b", sources="LabServer69 ~/rest_coflo140/dev/at154 (not tracked)",
                 error_scales={"*_rendered_picture_*": "+-10 % of the picture's mean brightness, 8 x 8 pixels (box: 4 x 4)"})
    write(out, "WL140B: 물체를 옮겼을 때 generator의 빛, 154 경로와 여러 배치 학습", body, dict(step1=first, inputs_swapped=swap, step2=tests, pictures={s: dict(p, rows=[{k: v for k, v in r.items()} for r in p["rows"]]) for s, p in pics.items()}, partition=parts), facts)


if __name__ == "__main__":
    main()
