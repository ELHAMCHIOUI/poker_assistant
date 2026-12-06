# Banc d'essai : moteur contre adversaires de reference

Tete-a-tete, 100 BB, 1500 donnes dupliquees par adversaire (3000 mains), graine 20261111. Solveur river inactif (heuristique seule). Duree : 1131 s.

Gain en BB pour 100 mains ; entre crochets, l'intervalle de confiance a 95 %. Un intervalle qui contient 0 ne permet pas de conclure.

| Joueur | Adversaire | BB/100 | IC 95 % | Conclusion |
|---|---|---|---|---|
| actuel | aleatoire | +147.7 | [+85.3 ; +210.1] | gagne |
| actuel | calling-station | +378.5 | [+294.3 ; +462.7] | gagne |
| actuel | serre-agressif | +16.5 | [-4.0 ; +36.9] | non concluant |
| actuel | origine | +8.5 | [-24.9 ; +41.9] | non concluant |
| actuel | rock | +38.1 | [+22.7 ; +53.5] | gagne |
| actuel | tag | +16.6 | [-6.8 ; +39.9] | non concluant |
| actuel | lag | -6.6 | [-39.4 ; +26.1] | non concluant |
| actuel | station-large | +134.2 | [+78.7 ; +189.6] | gagne |
| actuel | maniac | -34.5 | [-109.4 ; +40.5] | non concluant |
| actuel | shover | -75.8 | [-113.0 ; -38.7] | perd |
| origine | aleatoire | +274.7 | [+213.0 ; +336.5] | gagne |
| origine | calling-station | +264.0 | [+218.8 ; +309.1] | gagne |
| origine | serre-agressif | +50.1 | [+18.7 ; +81.5] | gagne |
| origine | rock | +28.2 | [+9.7 ; +46.6] | gagne |
| origine | tag | +24.6 | [-4.8 ; +54.0] | non concluant |
| origine | lag | +60.8 | [+18.8 ; +102.9] | gagne |
| origine | station-large | +122.0 | [+88.2 ; +155.8] | gagne |
| origine | maniac | +513.6 | [+401.0 ; +626.1] | gagne |
| origine | shover | +518.8 | [+342.0 ; +695.7] | gagne |
