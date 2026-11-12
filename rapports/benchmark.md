# Banc d'essai : moteur contre adversaires de reference

Tete-a-tete, 100 BB, 1500 donnes dupliquees par adversaire (3000 mains), graine 20261111. Solveur river inactif (heuristique seule). Duree : 729 s.

Gain en BB pour 100 mains ; entre crochets, l'intervalle de confiance a 95 %. Un intervalle qui contient 0 ne permet pas de conclure.

| Joueur | Adversaire | BB/100 | IC 95 % | Conclusion |
|---|---|---|---|---|
| actuel | aleatoire | +147.7 | [+85.3 ; +210.1] | gagne |
| actuel | calling-station | +378.5 | [+294.3 ; +462.7] | gagne |
| actuel | serre-agressif | +16.5 | [-4.0 ; +36.9] | non concluant |
| actuel | origine | +8.5 | [-24.9 ; +41.9] | non concluant |
| origine | aleatoire | +274.7 | [+213.0 ; +336.5] | gagne |
| origine | calling-station | +264.0 | [+218.8 ; +309.1] | gagne |
| origine | serre-agressif | +50.1 | [+18.7 ; +81.5] | gagne |
