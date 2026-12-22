R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "msplit2 start $(date +%T)" >> $D/chain.status
$R msplit2 run $D/main halves=0,1 only=MSPLIT
echo "msplit2 end $(date +%T) $(tail -1 $D/msplit2.status)" >> $D/chain.status
