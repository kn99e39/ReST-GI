#!/bin/bash
# batches.sh: writes the lists of runs of worklogs 166A and 179 to results/coflo166a/lists (a to e), each made for ONE taking of the GPU lock (many.sh SECONDS LIST; the seconds of a list add up to less than 600):
#   a  Lego kept; LR3: times kept (order sofa, table, lamp; 4 samples), look kept, times anew; five test files
#   b  Lego anew, anew with seed 1, kept with torch at 75 % of the card; LR3: times kept and anew in the order table, sofa, lamp, and at 1 sample
#   c  LR3: look anew, look anew with seed 1; four test files
#   d  three long test files      e  six test files; LR3: look kept again (the first run of list a stopped with the lamp, before the script caught that), and the trial arm guarded: times and look; Lego with torch at 75 % of the card, both arms, short (whether it fits)
# Run them with: bash experiments/coflo166a/many.sh 590 C:/Projects/ReST-GI/results/coflo166a/lists/a.txt   (and b to e), one at a time.
W=$(cd "$(dirname "$0")/../.." && pwd -W); A=C:/Projects/ReST-GI/results/coflo166a; O=C:/Projects/ReST-GI/results/coflo179; mkdir -p $A/lists $O/tests
t() { echo "$1 $O/tests/$2.log coflo179/one_test.py $W $2"; }
l() { echo "$1 $A/lego_$2${3:+_75}.log coflo166a/lego_light.py $2 $A/lego_$2${3:+_75} ${3:-}"; }
f() { echo "$1 $A/lr3_$2_$3${5:+_$5}${6:+_$6}.log coflo166a/first_frame.py $2 $A/lr3_$2_$3${5:+_$5}${6:+_$6} $3 $4 ${6:-}"; }      # seconds, mode, arm, order, its letter, samples
S=sofa,table,lamp; T=table,sofa,lamp
{ l 100 kept; f 80 time kept $S A 4; f 100 look kept $S; f 80 time anew $S A 4; t 60 test_coflo_scene_kernel; t 30 test_coflo_direct_source; t 35 test_coflo_even_packets; t 35 test_coflo_first_hit_renderer; t 35 test_coflo_light_kernels; } > $A/lists/a.txt
{ l 90 anew; l 90 anew1; l 90 kept .75; f 75 time kept $T B 4; f 75 time anew $T B 4; f 75 time kept $S A 1; f 75 time anew $S A 1; } > $A/lists/b.txt
{ f 110 look anew $S; f 100 look anew1 $S; t 100 test_coflo_first_hit; t 85 test_coflo_first_hit_tracer; t 85 test_coflo_delta_chains; t 65 test_coflo_cluster_relation; } > $A/lists/c.txt
{ t 290 test_coflo_medium_first_hit; t 165 test_coflo_reconstructor; t 110 test_coflo_sky_map; } > $A/lists/d.txt
{ t 50 test_coflo_kernel_camera; t 30 test_coflo_links; t 30 test_coflo_records; t 30 test_coflo_hit_address; t 35 test_coflo_angular_compile; t 30 test_coflo_representatives; f 100 look kept $S; f 80 time guarded $S A 4; f 100 look guarded $S
  echo "45 $A/lego_anew_75.log coflo166a/lego_light.py anew $A/lego_anew_75 .75 short"; echo "45 $A/lego_kept_75b.log coflo166a/lego_light.py kept $A/lego_kept_75b .75 short"; } > $A/lists/e.txt
for x in a b c d e; do echo "$x: $(awk '{s+=$1} END {print s}' $A/lists/$x.txt) s in $(wc -l < $A/lists/$x.txt) runs"; done
# f  Lego: the light kept at every point of every patch (which part of what the default differs by is the share of the points)
echo "100 $A/lego_every.log coflo166a/lego_light.py every $A/lego_every" > $A/lists/f.txt
# g  (22:45, after the PC stopped at 21:32 and 22:18: what list e had not finished or had not written whole, and list f, under one taking) LR3: look kept; the test file that ran into its limit of 50 s, and the new
#    test file once more; LR3 guarded: times and look; Lego: the light kept at every point; torch at 75 % of the card, both arms, short
{ f 100 look kept $S; t 80 test_coflo_kernel_camera; t 45 test_coflo_representatives; f 75 time guarded $S A 4; f 100 look guarded $S; echo "90 $A/lego_every.log coflo166a/lego_light.py every $A/lego_every"
  echo "45 $A/lego_anew_75.log coflo166a/lego_light.py anew $A/lego_anew_75 .75 short"; echo "45 $A/lego_kept_75b.log coflo166a/lego_light.py kept $A/lego_kept_75b .75 short"; } > $A/lists/g.txt
echo "g: $(awk '{s+=$1} END {print s}' $A/lists/g.txt) s in $(wc -l < $A/lists/g.txt) runs"
# h  (23:03) LR3: look kept in the order table, sofa, lamp: is what the first frame of the table shows in the order sofa, table, lamp the table's, or that of the second thing to begin
{ f 100 look kept $T B; } > $A/lists/h.txt
# i  (01-03 01:00) LR3, order table, sofa with "stay": the table stays where its last frame left it when the sofa begins. Is the one frame in which the image of the default differs (the first frame of the
#    second thing, list h) there when nothing but the new thing changes its place in it? All three arms, since these placements have no image yet.
for arm in kept anew anew1; do echo "$([ $arm = kept ] && echo 75 || echo 90) $A/lr3_look_${arm}_stay.log coflo166a/first_frame.py look $A/lr3_look_${arm}_stay $arm table,sofa 4 stay"; done > $A/lists/i.txt
