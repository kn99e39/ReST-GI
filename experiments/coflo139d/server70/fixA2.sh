R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "reprA2 start $(date +%T)" >> $D/chain.status
$R reprA2 run $D/reprA2 halves=0,1 launches=4096 only=REPR
echo "reprA2 end $(date +%T) $(tail -1 $D/reprA2.status)" >> $D/chain.status
echo "fixA2 start $(date +%T)" >> $D/chain.status
$R fixA2 run $D/mainA2 halves=0,1 only=C1
echo "fixA2 end $(date +%T) $(tail -1 $D/fixA2.status)" >> $D/chain.status
