"""worklog.py CODE END: worklog 174 (CODE: the commit of the code; END: the clock time at which the work ended): the worklog from its template (worklog.template.md in this folder): every marker @@name@@ becomes the table of that name out of results/coflo174/tables.md (markdown.py), so that no
number of a table is copied by hand. A marker without a table stops the script. No device is used."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; O = Path("C:/Projects/ReST-GI/results/coflo174")
LOG = HERE.parents[1] / "docs/worklogs/174_WORKLOG_SIXTEEN_SEGMENTS_OF_A_LINK_HOLD_AGAINST_256_SIXTEEN_RAYS_OF_A_BIN_ARE_0_03_POINTS_BEHIND_IN_LR3.md"
HEAD = dict(images="images against path tracing", gain_whole="gain over the default, whole image", gain_half="gain over the default, region (a)", gain_tenth="gain over the default, region (b)",
            gain_narrow="gain over the default, beside the rule: the tenth most through narrow ways", gain_unseen="gain over the default, beside the rule: the tenth most through links that 16 do not see",
            among="our own arms against the default", incident="incident light of the receivers", links="the links of the relation with 256 segments", holds="what the relation holds",
            times_lr3="a frame in motion, LR3", times_pillars="a frame in motion, pillars")
parts = re.split(r"^### ", (O / "tables.md").read_text(encoding="utf8"), flags=re.M)[1:]


def table(name):
    found = [p for p in parts if p.startswith(HEAD[name])]
    assert len(found) == 1, (name, len(found))
    title, _, body = found[0].partition("\n")
    return f"*{title.strip()}*\n\n{body.strip()}"


text = re.sub(r"^@@(\w+)@@$", lambda m: table(m.group(1)), (HERE / "worklog.template.md").read_text(encoding="utf8"), flags=re.M)
text = text.replace("@CODE@", sys.argv[1]).replace("@END@", sys.argv[2])
left = re.findall(r"@\w+@|\b(?:TITLE|COMMIT|SOFA_SAMPLES|VERIFY|TESTS|TIMES_TEXT)\b", text)
assert not left, left
LOG.write_text(text, encoding="utf8", newline="\n"); print("written", LOG.name, len(text), "characters")
