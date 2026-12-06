# Dados

Esta pasta guarda duas coisas de origem diferente.

- `rl_data/` vem no git. São os resultados das campanhas (CSV e JSON) que o
  relatório lê, a calibração SMAC e 24 instâncias pequenas (`rl_data/val/`,
  1,3 MB) usadas por `tests/test_ea_consistencia.py`.
- As bases geográficas de Minas Gerais não vêm no git. Elas são instaladas por
  `python -m wildfire.geoprep.baixa_bases_mg`, que baixa o anexo
  `bases_mg_v1.zip` da Release `bases-mg-v1` (243 MB) e confere o SHA-256.

## O que o pacote de bases contém

| Pasta | Conteúdo | Origem |
|---|---|---|
| `bc250/` | Seis camadas da BC250: limites de UF e de município, áreas densamente edificadas, massas d'água e as duas camadas de rodovias | IBGE, Base Cartográfica Contínua do Brasil 1:250.000 (BC250) |
| `vege_area/` | Polígonos de vegetação, com os campos fitogeográficos (`leg_uveg`, `cd_fito` e outros) | IBGE, mapeamento de vegetação |
| `pop_ibge/` | Grade populacional em células de 1 km (`BR1KM`, campos `TOTAL` e `TOTAL_DOM`) | IBGE, Grade Estatística |
| `altimetria/` | Modelo digital de elevação de MG já reamostrado (`mg_dem_cache.npy`) | AWS Terrain Tiles (formato *terrarium*), via `wildfire/geoprep/mg_altimetria.py` |
| `territorios/` | Terras indígenas, territórios quilombolas e unidades de conservação de MG | Serviço WFS do IBGE, com dados de FUNAI, INCRA e MMA |

As três bases do IBGE foram recortadas. O recorte guarda os registros que o
simulador lê com o retângulo de MG (longitude de −51,25 a −39,75; latitude de
−23,25 a −14,00). Os registros foram copiados byte a byte dos arquivos
nacionais, sem regravar geometria nem atributo. O script
`wildfire/geoprep/recorta_bases_mg.py` faz o recorte e confere cada camada: a
leitura do recorte é idêntica à leitura da base nacional. O arquivo
`BASES_MG_MANIFESTO.json`, dentro do pacote, lista cada arquivo com tamanho e
SHA-256 e conta as feições de cada camada antes e depois do recorte.

O relevo e os territórios já eram de MG e entram inteiros. O arquivo de relevo
é um `.npy` com um dicionário serializado (`allow_pickle=True`). O instalador só
o aceita se o SHA-256 do pacote bater com o publicado.

## Uso e atribuição

Todas as fontes são públicas. Quem reutilizar estes dados deve citar a fonte
original de cada camada (tabela acima). Para os Terrain Tiles, siga as regras
de atribuição da documentação do projeto Tilezen:
<https://github.com/tilezen/joerd/blob/master/docs/attribution.md>.
