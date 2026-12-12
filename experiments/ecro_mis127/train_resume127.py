"""Run the frozen WL118C trainer with durable checkpoint-only state additions.

The source text of experiments/ecro_stab118c/train118c.py is executed with persistence-only replacements (each must occur
exactly once). The forward pass, loss, gradients, lr schedule (24,000-step horizon), optimizer and sampled item order are
verbatim:
  - resume trims steps.jsonl to records with step <= the checkpoint step; a trailing record cut off by a hard kill (the log is
    flushed only at checkpoints) is dropped instead of failing the parse;
  - checkpoints also hold dead_run and the validation history, and are written atomically;
  - resuming from the final checkpoint (start == --steps) writes the result without running a step;
  - model.pt and result.json are written atomically.
"""

import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
FROZEN=(HERE.parent/"ecro_stab118c/train118c.py").resolve()


def trimmed(lines, start):
    """Records with step <= start; an unparsable line (only possible as the last, partially flushed one) is dropped."""
    kept=[]
    for index,line in enumerate(lines):
        try:
            record=json.loads(line)
        except json.JSONDecodeError:
            assert index==len(lines)-1, f"unparsable steps.jsonl line {index} is not the last"
            continue
        if record['step']<=start:
            kept.append(line)
    return kept


def main():
    src=FROZEN.read_text()
    amendments={
        "    fo = open(out / 'steps.jsonl', 'a' if A.resume else 'w')":
            """    if A.resume:
        steps_file = out / 'steps.jsonl'
        if steps_file.exists():
            history = _trimmed(steps_file.read_text().splitlines(), start)
            checkpoint_log = out / 'steps.trim.tmp'
            checkpoint_log.write_text(''.join(line + '\\n' for line in history))
            os.replace(checkpoint_log, steps_file)
    fo = open(out / 'steps.jsonl', 'a' if A.resume else 'w')""",
        "    dead_run, status, vhist = 0, 'completed', []":
            "    dead_run, status, vhist = (st['dead_run'], 'completed', st['vhist']) if A.resume else (0, 'completed', [])\n"
            "    step = start - 1",
        """            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': list(order),
                        'step': step + 1, 'k': K[0], 'arm': A.arm, 'seed': A.seed}, out / f'ckpt_{step + 1:05d}.pt')""":
            """            destination = out / f'ckpt_{step + 1:05d}.pt'
            tmp = destination.with_suffix('.tmp')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': list(order),
                        'step': step + 1, 'k': K[0], 'arm': A.arm, 'seed': A.seed, 'dead_run': dead_run, 'vhist': vhist}, tmp)
            os.replace(tmp, destination)""",
        "    torch.save(model.state_dict(), out / 'model.pt')":
            "    torch.save(model.state_dict(), out / 'model.tmp')\n    os.replace(out / 'model.tmp', out / 'model.pt')",
        "    (out / 'result.json').write_text(json.dumps(res, indent=1))":
            "    (out / 'result.tmp').write_text(json.dumps(res, indent=1))\n    os.replace(out / 'result.tmp', out / 'result.json')",
    }
    for old,new in amendments.items():
        assert src.count(old)==1,old
        src=src.replace(old,new)
    sys.path.insert(0,str(FROZEN.parent))
    exec(compile(src,str(FROZEN),"exec"),dict(__name__="__main__",__file__=str(FROZEN),_trimmed=trimmed))


if __name__=="__main__":
    main()
