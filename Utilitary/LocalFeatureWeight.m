function [feature_weight_vector, rede] = LocalFeatureWeight(Xtreinamento,Ytreinamento, rede, opcao, tipoNeuronio)


[rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolasso(Xtreinamento,Ytreinamento, rede, false,0, 0, false, 'gaussmf', tipoNeuronio, 'linear', opcao, 0, 0, false, '', 'sof', 0.1);
[Ysaida] = terceiraCamada(Xtreinamento, rede,[], indicesSelecionados, false, 'gaussmf', tipoNeuronio, 'linear');
[numeroPontos numeroVariaveis] = size(Ysaida); 
Ysaida=sign(Ysaida);
    Ysaida(Ysaida==-1,:) = 0;
   Ytreinamento= Ytreinamento(2:numeroPontos,:);
   Ysaida= Ysaida(2:numeroPontos,:);
    acertoTeste1 = length( Ytreinamento(Ysaida==Ytreinamento));
feature_weight_vector=1-(acertoTeste1/6);
end