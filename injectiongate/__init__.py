"""InjectionGate - a local, layered prompt-injection firewall.

Layer 1: rules.py       fast regex rules for well-known attack phrases
Layer 2: classifier.py  DeBERTa model that gives an injection score 0-1
gate.py                 runs the layers cheapest-first and returns a verdict
"""
