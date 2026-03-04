@echo off
echo Starting training...
python -u train_model.py > training_log.txt 2>&1
echo Done.
