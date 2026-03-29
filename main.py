"""
pgmpy Bayesian Network
Demonstrates probabilistic graphical models for medical diagnosis
"""

import warnings
warnings.filterwarnings('ignore')

import json
try:
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BayesianModel
    except ImportError:
        from pgmpy.models import BayesianNetwork as BayesianModel
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.estimators import MaximumLikelihoodEstimator
    PGMPY_IMPORT_ERROR = None
except Exception as exc:
    BayesianModel = None
    TabularCPD = None
    VariableElimination = None
    MaximumLikelihoodEstimator = None
    PGMPY_IMPORT_ERROR = exc

import numpy as np
import pandas as pd
from datetime import datetime
import networkx as nx

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class BayesianNetworkAnalyzer:
    def __init__(self):
        self.model = None
        self.inference = None
        self.results = {
            'network_structure': [],
            'cpds': {},
            'inference_results': [],
            'statistics': {}
        }
        self.synthetic_data = None
        
    def create_network_structure(self):
        """Create Bayesian Network structure for medical diagnosis"""
        print("Creating Bayesian Network structure...")

        if PGMPY_IMPORT_ERROR is not None:
            raise RuntimeError(
                "pgmpy could not be imported. Install the requirements and make sure "
                "torch loads correctly before importing numpy/pandas/matplotlib."
            ) from PGMPY_IMPORT_ERROR
        
        # Define edges (conditional dependencies)
        edges = [
            ('Disease', 'Fever'),
            ('Disease', 'Cough'),
            ('Disease', 'Fatigue'),
            ('Fever', 'HighTemp'),
            ('Cough', 'SoreThroat')
        ]
        
        self.model = BayesianModel(edges)
        print(f"[OK] Network created with {len(self.model.nodes())} nodes")
        print(f"  Nodes: {list(self.model.nodes())}")
        print(f"  Edges: {self.model.edges()}")
        
        self.results['network_structure'] = {
            'nodes': list(self.model.nodes()),
            'edges': list(self.model.edges())
        }
        
    def define_cpds(self):
        """Define Conditional Probability Distributions"""
        print("\nDefining CPDs (Conditional Probability Distributions)...")
        
        # CPD for Disease (root node - no parents)
        cpd_disease = TabularCPD(
            variable='Disease',
            variable_card=2,  # Disease or No Disease
            values=[[0.3], [0.7]]  # P(Disease) and P(No Disease)
        )
        
        # CPD for Fever given Disease
        cpd_fever = TabularCPD(
            variable='Fever',
            variable_card=2,
            values=[[0.9, 0.1],      # P(Fever|Disease), P(Fever|No Disease)
                    [0.1, 0.9]],     # P(No Fever|Disease), P(No Fever|No Disease)
            evidence=['Disease'],
            evidence_card=[2]
        )
        
        # CPD for Cough given Disease
        cpd_cough = TabularCPD(
            variable='Cough',
            variable_card=2,
            values=[[0.8, 0.2],
                    [0.2, 0.8]],
            evidence=['Disease'],
            evidence_card=[2]
        )
        
        # CPD for Fatigue given Disease
        cpd_fatigue = TabularCPD(
            variable='Fatigue',
            variable_card=2,
            values=[[0.7, 0.1],
                    [0.3, 0.9]],
            evidence=['Disease'],
            evidence_card=[2]
        )
        
        # CPD for HighTemp given Fever
        cpd_hightemp = TabularCPD(
            variable='HighTemp',
            variable_card=2,
            values=[[0.85, 0.1],
                    [0.15, 0.9]],
            evidence=['Fever'],
            evidence_card=[2]
        )
        
        # CPD for SoreThroat given Cough
        cpd_sorethroat = TabularCPD(
            variable='SoreThroat',
            variable_card=2,
            values=[[0.75, 0.1],
                    [0.25, 0.9]],
            evidence=['Cough'],
            evidence_card=[2]
        )
        
        # Add CPDs to model
        self.model.add_cpds(
            cpd_disease, cpd_fever, cpd_cough, cpd_fatigue, 
            cpd_hightemp, cpd_sorethroat
        )
        
        # Validate CPDs
        if self.model.check_model():
            print("[OK] CPDs validated successfully")
        else:
            print("[ERROR] CPD validation failed")
        
        # Store CPD information
        self.results['cpds'] = {
            'Disease': [0.3, 0.7],
            'Fever_given_Disease': [[0.9, 0.1], [0.1, 0.9]],
            'Cough_given_Disease': [[0.8, 0.2], [0.2, 0.8]],
            'Fatigue_given_Disease': [[0.7, 0.1], [0.3, 0.9]],
            'HighTemp_given_Fever': [[0.85, 0.1], [0.15, 0.9]],
            'SoreThroat_given_Cough': [[0.75, 0.1], [0.25, 0.9]]
        }
        
        print("\n  CPD Definitions:")
        print("    P(Disease) = [0.3, 0.7]")
        print("    P(Fever|Disease) = [0.9, 0.1]")
        print("    P(Cough|Disease) = [0.8, 0.2]")
        print("    P(Fatigue|Disease) = [0.7, 0.1]")
        
    def perform_inference(self):
        """Perform exact inference using Variable Elimination"""
        print("\nPerforming inference...")
        
        self.inference = VariableElimination(self.model)
        
        # Scenario 1: Query disease probability without evidence
        print("\n  Scenario 1: Prior probability of Disease")
        result1 = self.inference.query(variables=['Disease'])
        inference_result_1 = {
            'scenario': 'Prior probability (no evidence)',
            'query': 'P(Disease)',
            'result': str(result1)
        }
        print(f"    {result1}")
        self.results['inference_results'].append(inference_result_1)
        
        # Scenario 2: Disease probability given HighTemp=Yes and SoreThroat=Yes
        print("\n  Scenario 2: Disease probability given symptoms")
        print("    Evidence: HighTemp=Yes (1), SoreThroat=Yes (1)")
        result2 = self.inference.query(
            variables=['Disease'],
            evidence={'HighTemp': 1, 'SoreThroat': 1}
        )
        inference_result_2 = {
            'scenario': 'Evidence: HighTemp=Yes, SoreThroat=Yes',
            'query': 'P(Disease | HighTemp, SoreThroat)',
            'result': str(result2),
            'probability_disease': float(result2.values[1])
        }
        print(f"    {result2}")
        self.results['inference_results'].append(inference_result_2)
        
        # Scenario 3: Only Fever evidence
        print("\n  Scenario 3: Disease probability given Fever")
        print("    Evidence: HighTemp=Yes (1)")
        result3 = self.inference.query(
            variables=['Disease'],
            evidence={'HighTemp': 1}
        )
        inference_result_3 = {
            'scenario': 'Evidence: HighTemp=Yes',
            'query': 'P(Disease | HighTemp)',
            'result': str(result3),
            'probability_disease': float(result3.values[1])
        }
        print(f"    {result3}")
        self.results['inference_results'].append(inference_result_3)
        
        # Scenario 4: Multiple evidence
        print("\n  Scenario 4: Disease with all symptoms")
        print("    Evidence: HighTemp=Yes (1), SoreThroat=Yes (1), Fatigue=Yes (1)")
        result4 = self.inference.query(
            variables=['Disease'],
            evidence={'HighTemp': 1, 'SoreThroat': 1, 'Fatigue': 1}
        )
        inference_result_4 = {
            'scenario': 'Evidence: HighTemp=Yes, SoreThroat=Yes, Fatigue=Yes',
            'query': 'P(Disease | all_symptoms)',
            'result': str(result4),
            'probability_disease': float(result4.values[1])
        }
        print(f"    {result4}")
        self.results['inference_results'].append(inference_result_4)
        
    def predict_belief(self, evidence_dict):
        """Make prediction given evidence"""
        belief = self.inference.query(
            variables=['Disease'],
            evidence=evidence_dict
        )
        return float(belief.values[1])  # Return P(Disease=Yes)
        
    def generate_predictions(self):
        """Generate predictions for multiple scenarios"""
        print("\nGenerating predictions for different scenarios...")
        
        scenarios = [
            {'name': 'No symptoms', 'evidence': {}},
            {'name': 'Only fever', 'evidence': {'HighTemp': 1}},
            {'name': 'Only cough', 'evidence': {'SoreThroat': 1}},
            {'name': 'Fever + Cough', 'evidence': {'HighTemp': 1, 'SoreThroat': 1}},
            {'name': 'All symptoms', 'evidence': {'HighTemp': 1, 'SoreThroat': 1, 'Fatigue': 1}}
        ]
        
        predictions = []
        for scenario in scenarios:
            prob_disease = self.predict_belief(scenario['evidence'])
            prediction = {
                'scenario': scenario['name'],
                'evidence': scenario['evidence'],
                'probability_disease': float(prob_disease)
            }
            predictions.append(prediction)
            print(f"  {scenario['name']}: P(Disease) = {prob_disease:.4f}")
        
        self.results['predictions'] = predictions
        
    def visualize_network(self):
        """Visualize Bayesian Network structure"""
        print("\nVisualizing network structure...")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create networkx graph
        G = nx.DiGraph()
        G.add_nodes_from(self.model.nodes())
        G.add_edges_from(self.model.edges())
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # Draw
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=1500, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, 
                               arrowsize=20, arrowstyle='->', ax=ax, width=2)
        
        ax.set_title('Bayesian Network - Medical Diagnosis', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('bayesian_network_structure.png', dpi=100, bbox_inches='tight')
        print("[OK] Saved: bayesian_network_structure.png")
        plt.close()
        
    def visualize_predictions(self):
        """Visualize disease probability for different scenarios"""
        print("\nVisualizing predictions...")
        
        predictions = self.results['predictions']
        scenarios = [p['scenario'] for p in predictions]
        probs = [p['probability_disease'] for p in predictions]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        bars = ax.bar(range(len(scenarios)), probs, color='steelblue', alpha=0.8)
        ax.set_ylabel('P(Disease)', fontsize=12)
        ax.set_xlabel('Scenario', fontsize=12)
        ax.set_title('Disease Probability Predictions', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios, rotation=45, ha='right')
        ax.set_ylim([0, 1.0])
        ax.grid(alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, prob in zip(bars, probs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{prob:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('disease_predictions.png', dpi=100, bbox_inches='tight')
        print("[OK] Saved: disease_predictions.png")
        plt.close()
        
    def save_results(self):
        """Save results to JSON"""
        print("\nSaving results...")
        
        output_file = 'bayesian_network_results.json'
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"[OK] Results saved to {output_file}")
        
    def run(self):
        """Run complete analysis pipeline"""
        print("="*60)
        print("pgmpy Bayesian Network - Medical Diagnosis System")
        print("="*60)
        
        self.create_network_structure()
        self.define_cpds()
        self.perform_inference()
        self.generate_predictions()
        self.visualize_network()
        self.visualize_predictions()
        self.save_results()
        
        print("\n" + "="*60)
        print("Analysis Complete!")
        print("="*60)

if __name__ == "__main__":
    analyzer = BayesianNetworkAnalyzer()
    analyzer.run()
