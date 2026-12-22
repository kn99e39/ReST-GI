R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
while ! grep -q "msplit end\|msplit smoke failed" <(tail -1 $D/chain.status); do sleep 30; done
echo "fixB smoke start $(date +%T)" >> $D/chain.status
$R fixB_smoke run $D/fixB_smoke halves=0 launches=2 packets=262144 spp=4 only=RFIX,C3 fields=$D/main/fields
grep -q "exit 0" $D/fixB_smoke.status || { echo "fixB smoke failed $(date +%T)" >> $D/chain.status; exit 1; }
echo "fixB start $(date +%T)" >> $D/chain.status
$R fixB run $D/main halves=0,1 only=RFIX,C3
echo "fixB end $(date +%T) $(tail -1 $D/fixB.status)" >> $D/chain.status
