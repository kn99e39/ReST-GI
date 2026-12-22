R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
while ! grep -q "fixB end\|fixB smoke failed\|msplit smoke failed" <(tail -1 $D/chain.status); do sleep 30; done
echo "h1 rerun start $(date +%T)" >> $D/chain.status
$R main run $D/main halves=1
echo "h1 rerun end $(date +%T) $(tail -1 $D/main.status)" >> $D/chain.status
