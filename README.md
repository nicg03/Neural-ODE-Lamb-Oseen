## Struttura

```
neural_ode_lamb_oseen/
├── config.py            
├── physics.py           
├── dataset.py           
├── models/
│   ├── feedforward.py   
│   ├── neural_ode.py    
│   ├── anode.py         
│   └── time_resnet.py   ??
├── train/
│   ├── train_feedforward.py
│   ├── train_neural_ode.py     
│   └── train_anode.py          
├── benchmarks/
│   ├── benchmark_integration_time.py   
│   └── benchmark_ff_query_time.py     
├── analysis/
│   ├── compare_consistency.py  
│   ├── step_invariance.py     
│   └── eval_accuracy.py      
├── control/
│   ├── mpc.py                
│   ├── pid.py                 
│   └── compare_controllers.py 
├── requirements.txt
└── (generate a run-time) data/  checkpoints/  figs/  results/
```


---

## Installazione

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Pipeline (ordine di esecuzione)

```bash
python3 dataset.py

python3 train/train_feedforward.py        # FeedForward  (paper: 20000 epoche, lr 1e-3)
python3 train/train_neural_ode.py         # Neural ODE   (paper: 100 epoche, lr 1e-3) -> Fig. 4
python3 train/train_anode.py              # ANODE        (paper: 100 epoche, lr 1e-3) -> Fig. 5

python3 benchmarks/benchmark_integration_time.py   # Fig. 1, 2 + Tab. 1, 2
python3 benchmarks/benchmark_ff_query_time.py      # Fig. 3 + Tab. 4

python3 analysis/compare_consistency.py            # Fig. 6, 7, 8, 9
python3 analysis/step_invariance.py                # Fig. 10
python3 analysis/eval_accuracy.py                  # Fig. 14 + RMSE

# 5. Controllo
python3 control/pid.py                             # baseline PID
python3 control/mpc.py --controller ff             # Fig. 11
python3 control/mpc.py --controller ff-t           # Fig. 12
python3 control/mpc.py --controller node           # Fig. 13
python3 control/compare_controllers.py             # Tabella 7
```

Tutte le figure finiscono in `figs/`, le tabelle (CSV/JSON) in `results/`.
Ogni script accetta `--device cpu|cuda` (default automatico).

---

## Mappa figura/tabella → script

| Paper            | Script                                      | Output                         |
|------------------|---------------------------------------------|--------------------------------|
| Fig. 1, Tab. 2   | `benchmarks/benchmark_integration_time.py`  | `fig01_…`, `table2_…csv` (dopri5, con NFE) |
| Fig. 2, Tab. 1   | `benchmarks/benchmark_integration_time.py`  | `fig02_…`, `table1_…csv` (rk4)  |
| Fig. 3, Tab. 4   | `benchmarks/benchmark_ff_query_time.py`     | `fig03_…`, `table4_…csv`        |
| Fig. 4           | `train/train_neural_ode.py`                 | `fig04_training_loss_node.pdf` |
| Fig. 5           | `train/train_anode.py`                      | `fig05_training_loss_anode.pdf`|
| Fig. 6           | `analysis/compare_consistency.py`           | `fig06_field_error.pdf`        |
| Fig. 7           | `analysis/compare_consistency.py`           | `fig07_vorticity.pdf`          |
| Fig. 8           | `analysis/compare_consistency.py`           | `fig08_vorticity_groundtruth.pdf` |
| Fig. 9           | `analysis/compare_consistency.py`           | `fig09_divergence.pdf`         |
| Fig. 10          | `analysis/step_invariance.py`               | `fig10_step_inv_{ff,node,anode}.pdf` |
| Fig. 11          | `control/mpc.py --controller ff`            | `fig11_mpc_ff.pdf`             |
| Fig. 12          | `control/mpc.py --controller ff-t`          | `fig12_mpc_ff_t.pdf`           |
| Fig. 13          | `control/mpc.py --controller node`          | `fig13_mpc_node.pdf`           |
| Fig. 14          | `analysis/eval_accuracy.py`                 | `fig14_node_vs_analytic.pdf`   |
| Tab. 7           | `control/compare_controllers.py`            | `table7_controllers.csv`       |

---

### Note
Ho notato che una maggiore attenzione al dataset, in particolare gestione delle singolarità, porta la rete MLP ad una comprensione accurata della fisica dei vortici (divergenza e vorticità). Probabilmente anche la trasposizione della matrice non era considerata. Ora dovrebbe essere la composizione migliore che ho trovato -> solo step invariance regge, ma ovvio per costruzione di rete. 