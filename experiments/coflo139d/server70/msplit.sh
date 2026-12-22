R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
while ! grep -q "supp end" <(tail -1 $D/chain.status); do sleep 30; done
echo "msplit smoke start $(date +%T)" >> $D/chain.status
$R msplit_smoke run $D/msplit_smoke halves=0 launches=2 packets=262144 spp=4 only=MSPLIT fields=$D/main/fields
grep -q "exit 0" $D/msplit_smoke.status || { echo "msplit smoke failed $(date +%T)" >> $D/chain.status; exit 1; }
echo "msplit start $(date +%T)" >> $D/chain.status
$R msplit run $D/main halves=0,1 only=MSPLIT
echo "msplit end $(date +%T) $(tail -1 $D/msplit.status)" >> $D/chain.status
