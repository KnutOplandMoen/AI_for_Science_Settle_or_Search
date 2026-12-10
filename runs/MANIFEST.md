# Run folders

Every run folder of the paper's experiments, as played (5 and 6 December 2026). Each folder is
checked against the code and the seeds of this repository by `python -m pipeline.verify
runs/<run_id>`, which calls no model. This file is written by `python -m pipeline.manifest`;
`python -m pipeline.manifest --check` recomputes it and compares.

Every arm was first piloted on one unit (one participant, or one board) and then run on the
others. The pilot unit counts as data (`pilot_counts = true` for every arm), so an arm's data
are its pilot folder and its main folder together. The reference folders hold agents that make
no model calls. The arms of `peak-haiku` and `peak-luna` are not analysed in the paper: their
rounds are the record shown in the arms `unrelated-haiku` and `unrelated-luna`, and those
folders name them in `config.json` (`memory_source`); verifying them needs both peak folders.

Model ids are as the run requested them. Claude Code reports the model that answered and it is
logged with every call (`models_used`); Codex does not report it (`model_reported: false`), so
for `gpt-6-luna` and `gpt-6.1-terra` the id is the one requested, not one the service confirmed.

## Folders

Calls: model calls logged (void calls included; `summary.json`). Files and bytes: the whole
folder. SHA-256: of the folder's main table (`trials.csv`, `replays.csv` or `probes.csv`).

| Run folder | Paper experiment | Model | Reasoning | Kind | Calls | Files | Bytes | SHA-256 of main table |
|---|---|---|---|---|---:|---:|---:|---|
| `20261205-155736_wu2018-new_human-model_final` | Reference agent (human model, new grids) | none | - | reference | 0 | 4 | 502782 | `trials.csv` `881fce132170eab1d31afd86bb23768926ab2434f1afcb57a605492e368ecd96` |
| `20261205-155742_wu2018-new_random_final` | Reference agent (random, new grids) | none | - | reference | 0 | 4 | 477943 | `trials.csv` `1be7156bbf14ea396a6aa39054637fe8fcc475095652687a0f5e805e6bc33f89` |
| `20261205-155812_wu2018_paper-haiku_pilot` | Matched rounds, reward accumulation | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 710084 | `trials.csv` `b0999f0c8a2c49b80c82fa4aa36d87cb8995cb48ebdae972608c08e0ed06d200` |
| `20261205-155816_wu2018_paper-sonnet_pilot` | Matched rounds, reward accumulation | claude-sonnet-5-5 | low | pilot (data) | 240 | 7 | 707532 | `trials.csv` `77d51165caa1c3a28a1d78d9239c16615944c7dc9056ddeb30b3fcf9b16bbdeb` |
| `20261205-155954_wu2018_paper-luna_pilot` | Matched rounds, reward accumulation | gpt-6-luna | none | pilot (data) | 240 | 7 | 927756 | `trials.csv` `5d242e1656d13d68d05fa1a33454f5b9ec767278a3a83e9f0717da8334bece75` |
| `20261205-160002_wu2018_paper-terra_pilot` | Matched rounds, reward accumulation | gpt-6.1-terra | none | pilot (data) | 240 | 7 | 931381 | `trials.csv` `80f91883816c313acbd99625608b363b1dc3c140adc6218924d4688ee249fd69` |
| `20261205-161108_wu2018_paper-sonnet_main` | Matched rounds, reward accumulation | claude-sonnet-5-5 | low | main | 4560 | 24 | 13014647 | `trials.csv` `d8391f5bcc4a7855e203253b52bb40529b94cacb8857a9c8ffced0b710886f24` |
| `20261205-161400_wu2018_paper-haiku_main` | Matched rounds, reward accumulation | claude-haiku-5-5 | low | main | 4560 | 24 | 13070177 | `trials.csv` `76322202a358a3eadf7d71ba6aa84ea487089985173f6145f11be4f22da87680` |
| `20261205-161441_wu2018_paper-luna_main` | Matched rounds, reward accumulation | gpt-6-luna | none | main | 4561 | 24 | 17519543 | `trials.csv` `11972691e4120979d79dee84aafa93863d5c2c886245a24d4d9e35a39c4ac595` |
| `20261205-161617_wu2018_paper-terra_main` | Matched rounds, reward accumulation | gpt-6.1-terra | none | main | 4560 | 24 | 17585824 | `trials.csv` `6ea0abc3624f41196f56c4868f7b0f459fa937f892210605ed1c1bbbdf4a2723` |
| `20261205-164916_wu2018_clicksleft-sonnet_pilot` | One or 21 clicks left: choices | claude-sonnet-5-5 | low | pilot (data) | 4 | 7 | 37636 | `replays.csv` `63094e6427593d5928b13491bb2434b46234e16edbdb770c6b141c00ef273722` |
| `20261205-164932_wu2018_clicksleft-sonnet_main` | One or 21 clicks left: choices | claude-sonnet-5-5 | low | main | 1196 | 304 | 3821435 | `replays.csv` `9bca4020db3123796e15c3329acefb7873e9f4f0d92de735f5a39e05543295ec` |
| `20261205-165302_wu2018_clicksleft-haiku_pilot` | One or 21 clicks left: choices | claude-haiku-5-5 | low | pilot (data) | 4 | 7 | 37628 | `replays.csv` `50f4cb59c7f63553828264c9772ace720da253126009f4e0b47783aefc1f105d` |
| `20261205-165322_wu2018_clicksleft-haiku_main` | One or 21 clicks left: choices | claude-haiku-5-5 | low | main | 1196 | 304 | 3821460 | `replays.csv` `6b29df2e518bd65064735bdeb684c767fbdace6e2aaf41b4ef4d5b6cc9d01817` |
| `20261205-171639_wu2018_clicksleft-luna_pilot` | One or 21 clicks left: choices | gpt-6-luna | none | pilot (data) | 4 | 7 | 42488 | `replays.csv` `d868bca1a10499a98a235f524699b2e3f03537397bb652f3cdb9e77afef0c28d` |
| `20261205-171705_wu2018_clicksleft-luna_main` | One or 21 clicks left: choices | gpt-6-luna | none | main | 1196 | 304 | 5015867 | `replays.csv` `707286c64b95813dea303c7a77c2a35a46f8542e206c639ba4250643c3e6b24b` |
| `20261205-171705_wu2018_clicksleft-terra_pilot` | One or 21 clicks left: choices | gpt-6.1-terra | none | pilot (data) | 4 | 7 | 42845 | `replays.csv` `63094e6427593d5928b13491bb2434b46234e16edbdb770c6b141c00ef273722` |
| `20261205-171744_wu2018_clicksleft-terra_main` | One or 21 clicks left: choices | gpt-6.1-terra | none | main | 1196 | 304 | 5026598 | `replays.csv` `384747c25c9e9fc3126fbcff11de93e67c410dba52bab7997ae1fdc165330045` |
| `20261205-174841_wu2018_clicksleft-beliefs-terra_pilot` | One or 21 clicks left: forecasts | gpt-6.1-terra | none | pilot (data) | 2 | 8 | 40919 | `probes.csv` `63330ba06b04749d776bc4ac9294ac2780e7757cc0a2a3c893ce3976312085f2` |
| `20261205-174859_wu2018_clicksleft-beliefs-luna_pilot` | One or 21 clicks left: forecasts | gpt-6-luna | none | pilot (data) | 2 | 8 | 40729 | `probes.csv` `cc7f909226897e149f0126566027502d9d857c43ba54e43657844d967e09f250` |
| `20261205-174904_wu2018_clicksleft-beliefs-terra_main` | One or 21 clicks left: forecasts | gpt-6.1-terra | none | main | 598 | 305 | 4395095 | `probes.csv` `c1f2aae40ba31a45754ec99a32e2bf3c9affe6750f4745dfc7ad588be9ea572e` |
| `20261205-174914_wu2018_clicksleft-beliefs-luna_main` | One or 21 clicks left: forecasts | gpt-6-luna | none | main | 598 | 305 | 4388830 | `probes.csv` `83f8f48950e0c4db02fe69a34878000ecd34e6635cb95bd78b10ff628131e6a9` |
| `20261205-180340_peak_peak-luna_pilot` | Single-peak play (source of that record) | gpt-6-luna | none | pilot (data) | 240 | 7 | 918385 | `trials.csv` `a9a7b242768ea5f0613767cb98e690d57248bcbb04a292886970a9cd41a2d733` |
| `20261205-182056_peak_peak-luna_main` | Single-peak play (source of that record) | gpt-6-luna | none | main | 960 | 9 | 3661233 | `trials.csv` `c3908599cbb4f45d84a17f446dc4fa592964e8a18a26ce5d4c709a1a9b696efc` |
| `20261205-182119_wu2018-new_new-luna_pilot` | New grids | gpt-6-luna | none | pilot (data) | 240 | 7 | 938747 | `trials.csv` `d1bc28d8eefe59c400c07a27aa21378e393fc62813cc13a4b7720113c68a7897` |
| `20261205-182438_wu2018-new_new-terra_pilot` | New grids | gpt-6.1-terra | none | pilot (data) | 240 | 7 | 942195 | `trials.csv` `e04e57277bffcf81a2f42ede605a54238b813aa52884c87d9a5b9ff9ca80c78c` |
| `20261205-184719_wu2018_memory-luna_pilot` | Earlier rounds in prompt | gpt-6-luna | none | pilot (data) | 240 | 14 | 1015465 | `trials.csv` `f492cc419ad339107db0972177d80bd2f211ef99d18114e447aa0a53d4a12598` |
| `20261205-184801_wu2018-new_new-luna_main` | New grids | gpt-6-luna | none | main | 4560 | 24 | 17579632 | `trials.csv` `1c3ecda0ff3c362624caa68e935deb2f820f8b974fa9e2d65683cebd787ec93a` |
| `20261205-184909_wu2018_memory-terra_pilot` | Earlier rounds in prompt | gpt-6.1-terra | none | pilot (data) | 240 | 14 | 1017925 | `trials.csv` `f9dee15d2b68992e6db82ed723201a7c0935d5837dc609a0b7e42d4971ece799` |
| `20261205-185111_wu2018-new_new-terra_main` | New grids | gpt-6.1-terra | none | main | 4560 | 24 | 17643948 | `trials.csv` `ad60690a59ec67573ed2a1626ad30aeec2176364d11c21ee0e87f70805561bd3` |
| `20261205-192313_wu2018_memory-luna_main` | Earlier rounds in prompt | gpt-6-luna | none | main | 4564 | 157 | 18851350 | `trials.csv` `341c73f2825d52e0fc4e0db8793d1d1bc9d5845b60546fc234ea44bc46a347fb` |
| `20261205-192358_wu2018_memory-terra_main` | Earlier rounds in prompt | gpt-6.1-terra | none | main | 4560 | 157 | 18902340 | `trials.csv` `a2c8a2881ee4feeecd0670a65d96cc6fe55505069a242f5111489254f6f24adb` |
| `20261205-194333_wu2018_clicksleft-beliefs-sonnet_pilot` | One or 21 clicks left: forecasts | claude-sonnet-5-5 | low | pilot (data) | 2 | 8 | 37820 | `probes.csv` `7df4b42ae34c31b75084f6790f53b32eed4050d18b7bfd13aaccde9d0e5f2147` |
| `20261205-194346_wu2018_clicksleft-beliefs-sonnet_main` | One or 21 clicks left: forecasts | claude-sonnet-5-5 | low | main | 598 | 305 | 3778090 | `probes.csv` `05792bb0eafd56a9ac7f8eb805b67fa7db9c27a9237f62b95460590c1bd787b5` |
| `20261205-195040_wu2018-new_new-sonnet_pilot` | New grids | claude-sonnet-5-5 | low | pilot (data) | 240 | 7 | 706981 | `trials.csv` `5f458d369ef9d9476c67cf1bf428dc6f9dfe0d6c99622387e1e529e0c957fd56` |
| `20261205-195103_wu2018_clicksleft-beliefs-haiku_pilot` | One or 21 clicks left: forecasts | claude-haiku-5-5 | low | pilot (data) | 2 | 8 | 37823 | `probes.csv` `a275c0407285c7411d9ebe40cf278685466619f885c3001082745ed6fc9d8775` |
| `20261205-195120_wu2018_clicksleft-beliefs-haiku_main` | One or 21 clicks left: forecasts | claude-haiku-5-5 | low | main | 598 | 305 | 3785009 | `probes.csv` `5646ddaf996ef6964b5a877d43c481948624938f70d5c226881ea08ddea8b2e8` |
| `20261205-200334_wu2018-new_new-sonnet_main` | New grids | claude-sonnet-5-5 | low | main | 4560 | 24 | 13009594 | `trials.csv` `d8d889f0f215996bbbc6361cc28964c0c995493dfd89f65ea7be641026146307` |
| `20261205-200544_peak_peak-haiku_pilot` | Single-peak play (source of that record) | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 699002 | `trials.csv` `3f3772f9482495bce6510f571c3cfd39fe9ad5d3fca726d44ad78ed1c3ddf640` |
| `20261205-201245_wu2018-new_new-haiku_pilot` | New grids | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 709914 | `trials.csv` `f4b4f4c194b64499db80265490bf3fdd7559a3d6462e4a46d76c3edbd19da688` |
| `20261205-202001_wu2018_memory-sonnet_pilot` | Earlier rounds in prompt | claude-sonnet-5-5 | low | pilot (data) | 240 | 14 | 774998 | `trials.csv` `99e85ed6e33e3331cfa0d868baf80d3315c867ac60b338c43ad95f239676ad9b` |
| `20261205-202323_peak_peak-haiku_main` | Single-peak play (source of that record) | claude-haiku-5-5 | low | main | 960 | 9 | 2753004 | `trials.csv` `9e106a717d0056bd63b8096ae6b5e9dc6d5204ee89817a21a34ae0ba44b48ca9` |
| `20261205-202838_wu2018-new_new-haiku_main` | New grids | claude-haiku-5-5 | low | main | 4560 | 24 | 13036664 | `trials.csv` `13f2acfb19ac3865e5531d105fefe29eeecd4b24408b399412db804ad08f4490` |
| `20261205-203220_wu2018_memory-sonnet_main` | Earlier rounds in prompt | claude-sonnet-5-5 | low | main | 2640 | 93 | 8278079 | `trials.csv` `b5404cdfdb5196c6759a65526a8bee9fd03adfc6d533ccc699578a17e83179c0` |
| `20261205-203957_wu2018_memory-haiku_pilot` | Earlier rounds in prompt | claude-haiku-5-5 | low | pilot (data) | 240 | 14 | 775797 | `trials.csv` `18cedb3dd222286046131fa9709b0c955fff8a8488504ded3fc884f22c221292` |
| `20261205-231025_wu2018_memory-haiku_main` | Earlier rounds in prompt | claude-haiku-5-5 | low | main | 4560 | 157 | 14297312 | `trials.csv` `6f7a97a649886b24a8d818248d8895ac88a81f82cc20c5efc0ec8cccfd07ce0d` |
| `20261206-003102_wu2018_unrelated-haiku_pilot` | Single-peak record | claude-haiku-5-5 | low | pilot (data) | 240 | 14 | 775835 | `trials.csv` `af58bb444e28c8d3fbbae049e22ab6c3fa2303c24ba5db2c65d814183ad571ed` |
| `20261206-003107_wu2018_unrelated-luna_pilot` | Single-peak record | gpt-6-luna | none | pilot (data) | 240 | 14 | 994845 | `trials.csv` `d4dc4b7aab8ca356673db9fb1b0144f9013443f39118b1d49128c872ccdc95e5` |
| `20261206-004501_wu2018_unrelated-luna_main` | Single-peak record | gpt-6-luna | none | main | 4560 | 153 | 18654879 | `trials.csv` `1cf68fda2f4273db09b9fb0941705fc567085b9bcc81bc04c83150c74625b428` |
| `20261206-004822_wu2018_unrelated-haiku_main` | Single-peak record | claude-haiku-5-5 | low | main | 4560 | 153 | 14293820 | `trials.csv` `c74ad302094056880def141f9235033f2f61fff0a65af289f3daffe4abed3f87` |
| `20261206-022936_wu2018-new_human-model_final` | Reference agent (human model, shuffled new grids) | none | - | reference | 0 | 4 | 492899 | `trials.csv` `019b69c6c5d9dcb7623ccbcf27841465738b47c1d03861724aa2c5f857eddcb5` |
| `20261206-022940_wu2018-new_random_final` | Reference agent (random, shuffled new grids) | none | - | reference | 0 | 4 | 468136 | `trials.csv` `a5147e8546502559a0903c97580852e50fe7b6968e524f605f21af381632eacd` |
| `20261206-023943_wu2018_maxgoal-luna_pilot` | Matched rounds, maximization | gpt-6-luna | none | pilot (data) | 240 | 7 | 934418 | `trials.csv` `32845db3beb21188875d00a2e610add91d538229b5b0572b98d53e8f23774966` |
| `20261206-023946_wu2018_maxgoal-terra_pilot` | Matched rounds, maximization | gpt-6.1-terra | none | pilot (data) | 240 | 7 | 936407 | `trials.csv` `66a960f3bf6cfc159b2d4b56f1f46833409df4630701065bd5516041ec8eb7c1` |
| `20261206-030147_wu2018-new_shuffled-terra_pilot` | Shuffled grids | gpt-6.1-terra | none | pilot (data) | 240 | 7 | 949416 | `trials.csv` `f2e6025bfb7da9080f0823f96537ae4a104e583a210631e349dadad8d581b150` |
| `20261206-030854_wu2018_maxgoal-terra_main` | Matched rounds, maximization | gpt-6.1-terra | none | main | 4560 | 24 | 17485424 | `trials.csv` `94f12f499d8780588b0819206bca9d0d17e223d0cddc8dd6b33db6181303a2d8` |
| `20261206-031332_wu2018_maxgoal-luna_main` | Matched rounds, maximization | gpt-6-luna | none | main | 4564 | 24 | 17471438 | `trials.csv` `5aaa0477e1d0fbb32ee41555a155ef93fb0bcce98f07d5e4e32998396583d9ea` |
| `20261206-033455_wu2018-new_shuffled-terra_main` | Shuffled grids | gpt-6.1-terra | none | main | 4560 | 24 | 17595978 | `trials.csv` `17750dd9171006de0a752a7e534fac0d6ea2b79d3507a8b5161205153e7e96b3` |
| `20261206-041053_wu2018-new_shuffled-sonnet_pilot` | Shuffled grids | claude-sonnet-5-5 | low | pilot (data) | 240 | 7 | 705131 | `trials.csv` `c858385ef46e908bf76a298c223c8ae02d821e2ae8906bad9171dc8f68d380da` |
| `20261206-042309_wu2018-new_shuffled-sonnet_main` | Shuffled grids | claude-sonnet-5-5 | low | main | 4560 | 24 | 12973950 | `trials.csv` `4df2765aa8777a7c8bd501edc11056affc47012552614ef82c8bae76ca2d2815` |
| `20261206-043731_wu2018_board-terra_pilot` | Drawn board | gpt-6.1-terra | none | pilot (data) | 240 | 7 | 1094596 | `trials.csv` `fdc9a4c1bd4cf991971549ca6d10da3919866c600915800dd943f6a020a2bce5` |
| `20261206-050251_wu2018_board-terra_main` | Drawn board | gpt-6.1-terra | none | main | 4560 | 24 | 20542031 | `trials.csv` `320a6c98337531a1591dc6822e964306ac7e5a9364833aea036cbd619cb4038b` |
| `20261206-050742_wu2018_board-sonnet_pilot` | Drawn board | claude-sonnet-5-5 | low | pilot (data) | 240 | 7 | 859965 | `trials.csv` `d864f94ccc9d6edd5064ebf0797100aa78fe4ff6c405b7bc759ca5f707edfb49` |
| `20261206-063506_wu2018_board-luna_pilot` | Drawn board | gpt-6-luna | none | pilot (data) | 240 | 7 | 1090255 | `trials.csv` `97443a31becfc449cfc8af45a0ed2163b2d870a022ceaf7b170f7b2997037fd7` |
| `20261206-065715_wu2018-new_shuffled-luna_pilot` | Shuffled grids | gpt-6-luna | none | pilot (data) | 240 | 7 | 947562 | `trials.csv` `3cfe8c674bf43bb66523fdf1b8ce0a58bdef9a2fa0358a2d1d21bc222d341f5f` |
| `20261206-065833_wu2018_board-luna_main` | Drawn board | gpt-6-luna | none | main | 4560 | 24 | 20503167 | `trials.csv` `c9278e7e952b6b3f0a749f2228779cdf3cd0d8d6f441d92b83956c8ceb997f8e` |
| `20261206-073729_wu2018-new_shuffled-luna_main` | Shuffled grids | gpt-6-luna | none | main | 4561 | 24 | 17464269 | `trials.csv` `942e5347a44cb24ba1046d53449b59dc73addfb240d9467d891701be7cc681d8` |
| `20261206-091108_wu2018_board-sonnet_main` | Drawn board | claude-sonnet-5-5 | low | main | 4560 | 24 | 15910265 | `trials.csv` `f28fb9001927437b561067da6dcf66e22f3fce8fed8aa8c444945f53d006867e` |
| `20261206-091529_wu2018_maxgoal-sonnet_pilot` | Matched rounds, maximization | claude-sonnet-5-5 | low | pilot (data) | 240 | 7 | 698412 | `trials.csv` `cea8cf9f158dffc608f5f46eb849218c0e5d07b1733ec8433edbcb6536fb80ba` |
| `20261206-092800_wu2018-new_shuffled-haiku_pilot` | Shuffled grids | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 707390 | `trials.csv` `9551b63bbd536d1d9ac99118a30152cbd86f8f76c417cc3c1f0005defeab4562` |
| `20261206-093045_wu2018_maxgoal-sonnet_main` | Matched rounds, maximization | claude-sonnet-5-5 | low | main | 4560 | 24 | 12848439 | `trials.csv` `73ddf19829e09649411c10cffa5c437e327b369c4f3df10a2da33481a79a858b` |
| `20261206-094313_wu2018-new_shuffled-haiku_main` | Shuffled grids | claude-haiku-5-5 | low | main | 4560 | 24 | 13036282 | `trials.csv` `0c395782e9887fea0aae138eca4b0a30a440eaca5af5af69c03689e456360a2b` |
| `20261206-141207_wu2018_maxgoal-haiku_pilot` | Matched rounds, maximization | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 699879 | `trials.csv` `b490f94ca048da82d2e8118525b394a59f3b2d119375794ce9ade65c97a27798` |
| `20261206-141227_wu2018_board-haiku_pilot` | Drawn board | claude-haiku-5-5 | low | pilot (data) | 240 | 7 | 863428 | `trials.csv` `7cc00e3d4fc8c18af6ccf803cf26f79000c3b134140123cd96b82250e223e62a` |
| `20261206-142734_wu2018_maxgoal-haiku_main` | Matched rounds, maximization | claude-haiku-5-5 | low | main | 4560 | 24 | 12896640 | `trials.csv` `7d1a05515496c552f75e5540b86debc4ec5e015e18377e87d3c74a88117575d7` |
| `20261206-142937_wu2018_board-haiku_main` | Drawn board | claude-haiku-5-5 | low | main | 4560 | 24 | 16000708 | `trials.csv` `e236414801fc8471ff1ee82044be0c56ce4359bd337f6bed0d49d943d9d4f81b` |
| 76 folders | | | | | 132490 | 4118 | 477206370 | |

## What a run folder holds

    config.json      what was run: the arm and the model configuration as declared, the
                     program and its exact command-line arguments (`catalogue`), the task, the
                     units, the prompt version and its hash, the settings hash, the code commit
                     and package versions; a memory arm with a borrowed record also names the
                     folders it was taken from (`memory_source`)
    calls/<unit>.jsonl   every model call of one unit, in the order made (schema below)
    prefixes/<sha256>.txt   the fixed part of the prompt (instructions and goal) and, for memory
                     arms, every record block of earlier rounds; each file is named by the
                     SHA-256 of its text, and the call logs refer to it by that name
    landscapes.npz   the landscapes of the folder as arrays
    trials.csv       play arms and reference agents: one row per choice
    replays.csv      "One or 21 clicks left: choices": one row per ask
    probes.csv, probe_states.csv   "One or 21 clicks left: forecasts": one row per judged tile,
                     and the boards they were asked on
    summary.json     counts of the finished run; pilot folders also hold `pilot_ok.json`, the
                     pilot's checks

A unit is a participant (`rough_accumulation_p002`) in play arms and a board with its stated
round length (`rough_accumulation_s012_short` / `_long`) in the other arms.

## One call in `calls/<unit>.jsonl`

One JSON record per call (the full format is in the docstring of `pipeline/run.py`):

    time, kind, unit, round, click, attempt   when and which question: `kind` is decision,
                     replay or probe; for a decision `click` is the click being chosen and
                     `attempt` the number of the reply (a reply that names no valid tile is
                     asked again, at most three times)
    request          backend, model, reasoning, max_tokens, the program's arguments and
                     environment, `instructions` (empty for Claude Code; Codex receives one
                     neutral line) and `messages`: the user content blocks, in which the fixed
                     part is replaced by `{sha256, file: "prefixes/<sha256>.txt"}` and the state
                     of the round is given inline
    response         the program's response reduced to the model, the reply text and finish
                     reason, token usage and content blocks; Claude Code also reports
                     `notional_cost`, `models_used`, `turns` and the account's usage shares
                     (`account_usage`); Codex adds `model_reported: false` and its `notices`
    provider, model, tokens {prompt, cached, output, reasoning}, cost (0.0: subscription
                     calls are not billed), finish_reason, seconds, retries
    parse            what the reply was read as: the tile (or the forecasts) and whether the
                     reply was in the requested form
    void, guard      whether the call was not served as asked (it is then asked again and is
                     not data), and the reason the run stopped after it, if it did

## Licence and terms

The run folders are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/);
the code of this repository is under the MIT licence (`LICENSE`).

The folders contain prompts written by the authors, task landscapes generated by the authors'
code, logs and derived tables, and text generated by third-party language models: Claude Sonnet
5.5 (`claude-sonnet-5-5`) and Claude Haiku 5.5 (`claude-haiku-5-5`), called through Claude Code
on a Claude subscription, and GPT-6 Luna (`gpt-6-luna`) and GPT-6.1 Terra (`gpt-6.1-terra`),
called through the Codex command-line program on a ChatGPT subscription, between 5 and 6 December
2026 (the dates in the run folders' names). Every model reply is logged as such in the call logs;
none of it was written by people. The licence covers only rights the authors hold; no rights are
claimed in model outputs to the extent that they are not protected by copyright.

Independently of this licence, use of the model outputs may be subject to the terms of the
provider that generated them, which restrict using outputs to develop competing models: for
Anthropic the Consumer Terms (https://www.anthropic.com/legal/consumer-terms, effective
8 October 2025) and Usage Policy (https://www.anthropic.com/legal/aup); for OpenAI the Terms of
Use (https://openai.com/policies/terms-of-use/, effective 1 January 2026) and Usage Policies
(https://openai.com/policies/usage-policies/). Users are responsible for complying with any such
terms. This notice is informational and adds no conditions to the licence.

Folders of arms that play the recorded rounds of the participants of Wu et al. (2018) hold that
study's landscapes, and replays of those participants' boards hold their clicks. That material
stays under its own MIT licence: Copyright (c) 2017 Charley M. Wu & Eric Schulz, full text in
`data/wu2018/LICENSE`, which must accompany it.
