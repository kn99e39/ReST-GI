R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "fixC start $(date +%T)" >> $D/chain.status
$R fixC run $D/main halves=0,1 only=C4
echo "fixC end $(date +%T) $(tail -1 $D/fixC.status)" >> $D/chain.status
grep -q "exit 0" $D/fixC.status || exit 1
echo "fixC2 start $(date +%T)" >> $D/chain.status
$R fixC2 run $D/sss2 view=sss:2 halves=0,1 only=C4
echo "fixC2 end $(date +%T) $(tail -1 $D/fixC2.status)" >> $D/chain.status
