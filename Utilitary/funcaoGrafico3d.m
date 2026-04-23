function funcaoGrafico3dfuncaoGrafico3d(X,Y,mid, colors, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida)
bins1 = (min(X(:,1)):0.1:max(X(:,1)));
 bins2 = (min(X(:,2)):0.1:max(X(:,2)));
    z(1:length(bins1),1:length(bins2))=0;
for i=1:length(bins1)
    for j=1:length(bins2)
        xv = [bins1(i) bins2(j)];
        z(i,j) = terceiraCamada(xv, rede, bestSelectedVars, indicesSelecionados,normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
    end
end
figure
 hold on;
 for i=1:length(X)
 	plot(X(i,1),X(i,2),colors{Y(i)+2},'MarkerSize', 15);
 end
 for i=1:size(mid,1)
     plot(mid(i,1),mid(i,2),'ks','MarkerSize', 10);
 end
[C,h] = contour(bins1,bins2,z',50);
%set(h,'ShowText','on','TextStep',get(h,'LevelStep')*2)
colorbar;

% 
figure;
hold on;
surf(bins1,bins2,z');

end