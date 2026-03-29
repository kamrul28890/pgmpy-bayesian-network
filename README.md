# pgmpy Bayesian Network

This project demonstrates probabilistic graphical modeling with pgmpy through a small medical diagnosis example. It builds a Bayesian network, defines CPDs manually, performs exact inference, and visualizes both the graph structure and scenario-level disease probabilities.

[Read the full project report](report.pdf)

## What This Repo Includes

- `main.py` for model construction, inference, plotting, and export
- `requirements.txt` for dependencies
- `bayesian_network_results.json` with probabilities and scenario outputs
- `bayesian_network_structure.png` with the graph visualization
- `disease_predictions.png` with scenario probability comparisons
- `report.tex` and `report.pdf` for the written report

## Results Snapshot

- Network nodes: 6
- Directed edges: 5
- Prior probability of disease in current setup: 0.7000
- Probability with fever and cough evidence: 0.9455
- Probability with all symptoms present: 0.9811

## Techniques Used

- Bayesian network modeling
- conditional probability table definition
- exact inference with variable elimination
- scenario-based prediction
- network visualization with NetworkX and Matplotlib

## Visualizations

![Bayesian network structure](bayesian_network_structure.png)

![Disease predictions](disease_predictions.png)

## How To Run

```bash
python -m pip install -r requirements.txt
python main.py
```

## Output Files

- `bayesian_network_results.json`
- `bayesian_network_structure.png`
- `disease_predictions.png`
- `report.pdf`

## Notes

The code is written to support newer pgmpy releases that use `DiscreteBayesianNetwork`, while keeping the project simple enough to review quickly in a portfolio context.
