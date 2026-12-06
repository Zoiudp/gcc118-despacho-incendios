# Catálogo de parâmetros do simulador

Gerado por `python -m wildfire.experiments.catalogo_parametros` em 2026-12-06, lendo os valores do código. Não editar à mão: mude o código, rode o script de novo e registre a mudança em `CHANGELOG.md`.

## Paisagem, fogo e cenário das campanhas

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| resolução da grade | Detalhada (~2 km) |  | `run_gr.RESOLUCAO` | circunraio ≈ 2.004 m, célula de 10,43 km² |
| horizonte T | 360.0 | min | `run_gr.HORIZONTE` |  |
| multiplicador da taxa de propagação | 2.0 | × | `run_gr.ROS_MULT` | decisão do projeto (regime severo) |
| vento sintético | 12.0 m/s, de 90.0° |  | `bancada.carrega_app` | decisão do projeto |
| meia-largura do recorte | 0.15 | graus | `run_mip_cenarios.HALF` | decisão do projeto (≈1.060 km²); trunca o incêndio, ver PENDENCIAS D10 |
| postos por instância | 8 |  | `run_mip_cenarios.N_POSTOS` | decisão do projeto |
| peso de célula protegida / comum | 50.0 / 1.0 |  | `build_instance` | decisão do projeto |
| calor por área (Byram) | 18000.0 | kJ/m² | `build_instance` |  |
| semente das instâncias | 20260918 |  | `run_fase3.SEMENTE_INST` |  |

## Malha viária e velocidades

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| velocidade na malha (padrão) | 80 | km/h | `simulador_hexagonal.SPEED_ROAD_BASE` | decisão do projeto |
| velocidade fora da malha | 15 | km/h | `simulador_hexagonal.SPEED_OFFROAD_BASE` | decisão do projeto |
| amostragem da malha | 1000.0 | m | `build_instance` | [EA] (roads resolution 1000 m) |
| perfil de velocidade (padrão) | None |  | `build_instance(perfil_velocidade)` | None = 80 km/h em toda aresta |
| multiplicador de velocidade | 1.0 | × | `build_instance` |  |

Perfis por tipo de via (`velocidades.PERFIS`, km/h). Valores informados pelo autor em 06/12/2026, não conferidos na fonte; o mapeamento classe → tipo de via está no docstring do módulo.

| classe | brasil_estimado | braganca | uniforme_80 |
|---|---|---|---|
| autoestrada | 80 | 85 | 80 |
| pav_federal | 80 | 80 | 80 |
| pav_estadual | 80 | 45 | 80 |
| pav_municipal | 45 | 35 | 80 |
| primario | 45 | 30 | 80 |
| leito_natural | 25 | 30 | 80 |
| desconhecido | 45 | 35 | 80 |
| urbano | 35 | 35 | 80 |

## Recursos (guarnições)

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| direta: kind | ground |  | `ea_model.EA_DIRECT` |  |
| direta: attack | direct |  | `ea_model.EA_DIRECT` |  |
| direta: g_r | 3 |  | `ea_model.EA_DIRECT` |  |
| direta: n_r | 30.0 |  | `ea_model.EA_DIRECT` | [EA] Tab. 2 |
| direta: d_r | 15.0 |  | `ea_model.EA_DIRECT` |  |
| direta: a_r_m | 1000.0 |  | `ea_model.EA_DIRECT` | [EA] Tab. 2 |
| direta: s_r_m | 500.0 |  | `ea_model.EA_DIRECT` |  |
| direta: t_fr | 180.0 |  | `ea_model.EA_DIRECT` | [EA] Tab. 2 |
| direta: c_r | 1.0 |  | `ea_model.EA_DIRECT` |  |
| direta: speed_mpm | 250.0 |  | `ea_model.EA_DIRECT` |  |
| direta: speed_mult | 1.0 |  | `ea_model.EA_DIRECT` |  |
| indireta: kind | ground |  | `ea_model.EA_INDIRECT` |  |
| indireta: attack | indirect |  | `ea_model.EA_INDIRECT` |  |
| indireta: g_r | 3 |  | `ea_model.EA_INDIRECT` |  |
| indireta: n_r | 5.0 |  | `ea_model.EA_INDIRECT` | [EA] Tab. 2 |
| indireta: d_r | 15.0 |  | `ea_model.EA_INDIRECT` |  |
| indireta: a_r_m | 1000.0 |  | `ea_model.EA_INDIRECT` | [EA] Tab. 2 |
| indireta: s_r_m | 500.0 |  | `ea_model.EA_INDIRECT` |  |
| indireta: t_fr | 180.0 |  | `ea_model.EA_INDIRECT` | [EA] Tab. 2 |
| indireta: c_r | 1.0 |  | `ea_model.EA_INDIRECT` |  |
| indireta: speed_mpm | 250.0 |  | `ea_model.EA_INDIRECT` |  |
| indireta: speed_mult | 1.0 |  | `ea_model.EA_INDIRECT` |  |
| frota | 2 diretas + 1 indireta |  | `run_mip_cenarios` | decisão do projeto |
| teto de ataques g^r (campanhas) | 3 |  | `run_fase3.G_R` | parâmetro de [EA]; valor do projeto |
| raio de ataque | metade da distância entre centros (≈1.735 m) | m | `ea_model.raio_ataque / make_units(raio_derivado=True)` | divergência de [EA] (1.000 m), declarada |

Unidades: n_r, d_r e t_fr em min; a_r_m e s_r_m em m. O a_r_m do catálogo é substituído pelo raio derivado em `make_units`.

## Avaliador

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| burn_rule | timed |  | `ea_model.evaluate` |  |
| attacked_burns | True |  | `ea_model.evaluate` |  |
| identity_cover | False |  | `ea_model.evaluate` |  |
| check_windows | True |  | `ea_model.evaluate` |  |
| check_safety | True |  | `ea_model.evaluate` |  |
| safety_primeira_perna | True |  | `ea_model.evaluate` |  |
| rota_segura | False |  | `ea_model.evaluate` |  |
| water_capacity | True |  | `ea_model.evaluate` |  |
| tipo_limiar_m | None |  | `ea_model.evaluate` |  |
| direto_espera_fogo | True |  | `ea_model.evaluate` |  |
| argumentos das campanhas (KW) | {"water_capacity": false} |  | `run_gr.KW` | sobrepõe os padrões acima |

## Modelo exato (SCIP)

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| max_pos | 12 |  | `mip_ea.solve_ea_mip` |  |
| time_limit | 300.0 |  | `mip_ea.solve_ea_mip` |  |
| mip_gap | 0.0 |  | `mip_ea.solve_ea_mip` |  |
| solver | auto |  | `mip_ea.solve_ea_mip` |  |
| fiel | False |  | `mip_ea.solve_ea_mip` |  |
| sem_cortes | False |  | `mip_ea.solve_ea_mip` |  |
| posições no regime A | 16 |  | `run_fase3.MAX_POS` |  |
| limite de tempo do exato | 60.0 | s | `run_fase3.LIMITE_MIP` |  |
| folga da queima (fiel) | 0.01 | min | `mip_ea.EPS_T` |  |

## Heurísticas

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| construtiva: k_regret | 2 |  | `construct.greedy_regret` |  |
| construtiva: so_no_fim | True |  | `construct.greedy_regret` |  |
| construtiva: exigir_melhora | True |  | `construct.greedy_regret` |  |
| ordem das vizinhanças (VND) | relocate_intra, swap_inter, relocate_inter, two_opt, shift_position, remove, insert |  | `grasp.VND_ORDER` |  |
| GRASP original: alpha | 0.3 |  | `grasp.solve` | à mão |
| GRASP original: sorteios por vizinhança | 12 |  | `grasp.solve` | à mão |
| GRASP calibrado | {"alpha": 0.8962938713736, "tentativas_por_viz": 32} |  | `smac/incumbente_grasp.json` | SMAC3, 20 instâncias de treino |
| teto da busca local isolada | 10.0 | s | `run_fase3.PRAZO_BL` |  |
| orçamentos regime A | (1.0, 3.0, 10.0) | s | `run_fase3.ORC_A` |  |
| orçamentos regime B | ((5.0, (0,)), (20.0, (0, 1, 2))) | s, sementes | `run_fase3.ORC_B` |  |

## Incerteza (Fase 4)

| parâmetro | valor | unidade | onde | origem |
|---|---|---|---|---|
| semente dos cenários | 20261201 |  | `fase4_incerteza.SEMENTE_CEN` |  |
| cenários de treino / teste | 6 / 12 + 2 cantos |  | `fase4_incerteza` |  |
| faixas sorteadas | vento U[8,16] m/s; direção U[60,120]°; atraso U[0,30] min |  | `fase4_incerteza.cenarios` | decisão do desenho |
| cantos | [(16.0, 60.0, 30.0), (16.0, 120.0, 30.0)] | (m/s, graus, min) | `fase4_incerteza.CANTOS` |  |
| orçamento do GRASP | 20.0 | s | `fase4_incerteza.ORC_GRASP` |  |
| sorteios da busca local | 200 |  | `fase4_incerteza.SORTEIOS_BL` |  |
