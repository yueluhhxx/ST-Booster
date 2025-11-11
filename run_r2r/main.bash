export GLOG_minloglevel=2
export MAGNUM_LOG=quiet

flag1="--exp_name stbooster
      --run-type train
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS [0,1]
      TORCH_GPU_IDS [0,1]
      GPU_NUMBERS 1
      NUM_ENVIRONMENTS 2
      IL.iters 20000
      IL.lr 1.0e-5
      IL.log_every 200
      IL.ml_weight 1.0
      IL.sample_ratio 0.75
      IL.decay_interval 2000
      IL.load_from_ckpt False
      IL.is_requeue True
      IL.waypoint_aug  True
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      MODEL.USE_GAH True
      MODEL.GAH_WEIGHT 0.00001
      MODEL.value_pretrained_path snap_sap_pt/r2r_ce/32mlm_nosem/ckpts/model_step_100000.pt
      MODEL.pretrained_path snap_sap_pt/r2r_ce/32mlm_nosem/ckpts/model_step_100000.pt
      MODEL.MAP_DIM 11
      MODEL.MAP_RES 1.
      "

flag2=" --exp_name stbooster
      --run-type eval
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS [0]
      TORCH_GPU_IDS [0]
      GPU_NUMBERS 1
      NUM_ENVIRONMENTS 1
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      EVAL.CKPT_PATH_DIR data/ckpt.iter19600.pth
      MODEL.USE_GAH True
      MODEL.GAH_WEIGHT 0.00001
      MODEL.value_pretrained_path model_step_94000.pt
      IL.back_algo control
      MODEL.MAP_DIM 11
      MODEL.MAP_RES 1.
      "

flag3="--exp_name stbooster
      --run-type inference
      --exp-config run_r2r/iter_train.yaml
      SIMULATOR_GPU_IDS [0,1,2,3]
      TORCH_GPU_IDS [0,1,2,3]
      GPU_NUMBERS 4
      NUM_ENVIRONMENTS 4
      TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING True
      INFERENCE.CKPT_PATH ckpt/ckpt.iter9600.pth
      INFERENCE.PREDICTIONS_FILE preds.json
      IL.back_algo control
      "

mode=$1
case $mode in 
      train)
      echo "###### train mode ######"
      python -m torch.distributed.launch --nproc_per_node=2 --master_port 33433 run.py $flag1
      ;;
      eval)
      echo "###### eval mode ######"
      python -m torch.distributed.launch --nproc_per_node=1 --master_port $2 run.py $flag2
      ;;
      infer)
      echo "###### infer mode ######"
      python -m torch.distributed.launch --nproc_per_node=4 --master_port $2 run.py $flag3
      ;;
esac