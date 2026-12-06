# Banc d'essai : moteur contre adversaires de reference

Tete-a-tete, 100 BB, 1500 donnes dupliquees par adversaire (3000 mains), graine 20261111. Solveur river inactif (heuristique seule). Duree : 591 s.

Gain en BB pour 100 mains ; entre crochets, l'intervalle de confiance a 95 %. Un intervalle qui contient 0 ne permet pas de conclure.

| Joueur | Adversaire | BB/100 | IC 95 % | Conclusion |
|---|---|---|---|---|
| adapte | aleatoire | +288.3 | [+210.7 ; +365.9] | gagne |
| adapte | calling-station | +434.6 | [+362.1 ; +507.1] | gagne |
| adapte | serre-agressif | +36.6 | [+13.6 ; +59.7] | gagne |
| adapte | origine | -5.5 | [-38.8 ; +27.7] | non concluant |
| adapte | rock | +44.0 | [+27.5 ; +60.6] | gagne |
| adapte | tag | +18.9 | [-4.5 ; +42.4] | non concluant |
| adapte | lag | +19.2 | [-19.5 ; +57.9] | non concluant |
| adapte | station-large | +193.6 | [+140.9 ; +246.2] | gagne |
| adapte | maniac | +284.3 | [+170.1 ; +398.5] | gagne |
| adapte | shover | +351.6 | [+206.6 ; +496.5] | gagne |
