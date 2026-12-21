mkdir -p runs
P=${1:-data/covtype.data}
C="--dataset covertype --path $P --max-train 100000 --epochs 6 --workers 2 --bs 256"
python examples/train_deep.py $C --arch mlp --depth 1 --act tanh --width 64 --dropout 0 --monitor runs/A_shallow_tanh.json > runs/A.log 2>&1
python examples/train_deep.py $C --arch mlp --depth 4 --act relu --width 64 --dropout 0 --monitor runs/B_deep_mlp.json > runs/B.log 2>&1
python examples/train_deep.py $C --arch resnet --depth 4 --act relu --width 64 --expansion 1 --dropout 0.05 --monitor runs/C_resnet.json > runs/C.log 2>&1
echo DONE > runs/compare.done
