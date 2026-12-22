R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "resume start $(date +%T)" >> $D/chain.status
$R main run $D/main halves=0,1
echo "chain end $(date +%T) $(tail -1 $D/main.status)" >> $D/chain.status
