R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
while ! grep -q "chain end" <(tail -1 $D/chain.status); do sleep 30; done
echo "supp start $(date +%T)" >> $D/chain.status
$R psupp run $D/main halves=0 only=P1,P2,P3,P4,P5
echo "supp end $(date +%T) $(tail -1 $D/psupp.status)" >> $D/chain.status
