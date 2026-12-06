"""Infraestrutura comum das meta-heurísticas do ataque estendido (Fase 5).

  solution  — representação da solução, decodificador e reparo
  operators — biblioteca de vizinhanças sobre rotas com sequências de ataques

As meta-heurísticas (regret, GRASP, ALNS, feixe iterado) montam-se sobre estes
dois módulos e nunca falam diretamente com as restrições de [EA]: quem as conhece
é o decodificador.
"""
