R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
while ! grep -q "h1 rerun end" $D/chain.status; do sleep 20; done
echo "msplit smoke2 start $(date +%T)" >> $D/chain.status
$R msplit_smoke run $D/msplit_smoke halves=0 launches=2 packets=262144 spp=4 only=MSPLIT fields=$D/main/fields
grep -q "exit 0" $D/msplit_smoke.status && { echo "msplit start $(date +%T)" >> $D/chain.status; $R msplit run $D/main halves=0,1 only=MSPLIT; echo "msplit end $(date +%T) $(tail -1 $D/msplit.status)" >> $D/chain.status; } || echo "msplit smoke failed $(date +%T)" >> $D/chain.status
echo "fixB smoke start $(date +%T)" >> $D/chain.status
$R fixB_smoke run $D/fixB_smoke halves=0 launches=2 packets=262144 spp=4 only=RFIX,C3 fields=$D/main/fields
grep -q "exit 0" $D/fixB_smoke.status && { echo "fixB start $(date +%T)" >> $D/chain.status; $R fixB run $D/main halves=0,1 only=RFIX,C3; echo "fixB end $(date +%T) $(tail -1 $D/fixB.status)" >> $D/chain.status; } || echo "fixB smoke failed $(date +%T)" >> $D/chain.status
echo "tail done $(date +%T)" >> $D/chain.status
