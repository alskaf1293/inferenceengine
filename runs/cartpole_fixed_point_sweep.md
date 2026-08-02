# CartPole Fixed-Point Numeric Sweep

- artifact: `/home/gregoryv/Documents/inferenceengine/runs/cartpole_online_ops/cartpole_online_ops.npz`
- kernels: `value, policy`
- tolerance: `0.05`
- fp32 max abs vs artifact: `1.5421071197785352e-07`

| Numeric | Bits | Status | Max abs vs artifact | Max abs vs fp32 | Value err | Policy err |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q4_12 | 16 | `pass` | `0.0008084294095633826` | `0.0008084774017333984` | `0.0005580252554888698` | `0.0008084294095633826` |
| q3_10 | 13 | `pass` | `0.0044780522952809765` | `0.004477977752685547` | `0.0018549442053721332` | `0.0044780522952809765` |
| q3_9 | 12 | `pass` | `0.008384302295280976` | `0.008384227752685547` | `0.004076101191153647` | `0.008384302295280976` |
| q3_8 | 11 | `pass` | `0.0195662491980243` | `0.01956629753112793` | `0.01056779088048887` | `0.0195662491980243` |
| q2_8 | 10 | `pass` | `0.0195662491980243` | `0.01956629753112793` | `0.01056779088048887` | `0.0195662491980243` |
| q2_6 | 8 | `fail` | `0.05475619955220368` | `0.0547560453414917` | `0.04481049347750457` | `0.05475619955220368` |
| q1_7 | 8 | `fail` | `0.9537226490553132` | `0.9537225961685181` | `0.9212856205715307` | `0.9537226490553132` |
| q1_6 | 7 | `fail` | `0.9615351490553132` | `0.9615350961685181` | `0.9290981205715307` | `0.9615351490553132` |

## Artifacts
- csv: `/home/gregoryv/Documents/inferenceengine/runs/cartpole_fixed_point_sweep.csv`
- json: `/home/gregoryv/Documents/inferenceengine/runs/cartpole_fixed_point_sweep.json`
