name=WT

for T in 440 430 420; do
    echo $T

    dir=./$name/output/N_protein_100_N_PAR_0/traj
    catdcd -o $dir/$T.dcd -stride 10 $dir/llps_production_T_$T.00_idx_0.dcd

    dir=./$name/output/N_protein_100_N_PAR_10/traj    
    catdcd -o $dir/$T.dcd -stride 10 $dir/llps_production_T_$T.00_idx_0.dcd    

done
