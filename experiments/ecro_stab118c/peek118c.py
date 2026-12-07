"""Quick look at one train118c run (dev helper).   python peek118c.py <run_dir> [steps,comma,separated]"""
import json, sys

rd = sys.argv[1]
S = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,50,65,70,75,80,90,100,150,200,300,450,600,1000').split(',')]
r = [json.loads(l) for l in open(rd + '/steps.jsonl')]
for x in r:
    if x['step'] in S:
        print(x['step'], 'pt %.3g s %.3g g %.3g' % (x['pred_over_target'], x['single_over_t2'], x['global_over_th']),
              'gam %.3g' % x['gamma_star'], 't3 %.2f' % x['t3_rms'], 'gm2 %.2f' % x['gm2_rms'], 'preQ %.1f c %.1f' % (x['pre_Q'][0], x['pre_c'][0]),
              'Q<-20 %.2f c_sig %.3g' % (x['pre_Q'][5], x['pre_c'][6]),
              'g/v upd %.3g hc %.3g' % (x['adam'].get('upd', [0, 0])[1], x['adam']['head_c'][1]), 'gn %.3g' % x['gnorm_pre'],
              'L', [round(v, 3) for v in x['losses']])
mon = [(x['step'], [round(v, 3) for v in x['monitor_rel_l1']]) for x in r if 'monitor_rel_l1' in x]
print('monitor', mon[:2], mon[-3:])
pts = [x['pred_over_target'] for x in r]
print('min p/t 25-300 %.3g' % min(pts[25:300]), 'max t3 %.2f' % max(x['t3_rms'] for x in r))
