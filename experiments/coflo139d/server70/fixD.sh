R=~/ReST-GI/experiments/coflo139d/run70.sh
D=/ssd/nd/rest_coflo139d
echo "fixD smoke start $(date +%T)" >> $D/chain.status
$R fixD_smoke run $D/fixD_smoke halves=0 launches=2 packets=262144 spp=4 only=C1
grep -q "exit 0" $D/fixD_smoke.status || { echo "fixD smoke failed $(date +%T)" >> $D/chain.status; exit 1; }
echo "fixD start $(date +%T)" >> $D/chain.status
$R fixD run $D/main halves=0,1 only=P1,P2,P3,P4,C0,C1 fields=$D/main/fields
echo "fixD end $(date +%T) $(tail -1 $D/fixD.status)" >> $D/chain.status
echo "reprA start $(date +%T)" >> $D/chain.status
$R reprA run $D/reprA halves=0,1 launches=4096 only=REPR
echo "reprA end $(date +%T) $(tail -1 $D/reprA.status)" >> $D/chain.status
echo "fixD2 start $(date +%T)" >> $D/chain.status
$R fixD2 run $D/sss2A view=sss:2 halves=0,1 only=C0,C1
echo "fixD2 end $(date +%T) $(tail -1 $D/fixD2.status)" >> $D/chain.status
