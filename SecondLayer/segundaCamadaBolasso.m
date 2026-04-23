%=========================================================================%

% A Segunda camada é formada por unineurôns. Cada unineuron executa 
% uma agregação ponderada das saídas da primeira camada

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% rede -  Rede formada na primeira camada


% Algoritmo de treinamento: Extreme Learning Machine

% Saídas:

% rede formada após o treinamento
% Erro quadrado médio (RMSE)
% Método de Regularização: Bolasso 

%=========================================================================%


function [ rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolasso(Xtreinamento,Ytreinamento, rede, normalizarz, gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, imprimeRules, membershipnames, primeiracamadaopcao, forgettinfactor, Yidt)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada neurônio logico no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação
[numeroPontosY numeroVariaveisY] = size(Ytreinamento);
bestSelectedVars=[];
indicesSelecionados=[];
     %Utiliza as funções de ativação conforme a função de pertinência
    for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:rede.numeroNeuroniosFuzzy
               % Calcula a Função Gaussiana com os dados de Treinamento
                   % juntamente com o valor de sigma e de centro das
                   % funções de pertinência Gaussiana.
                   %mf_type = {'trapmf','gbellmf','trimf','gaussmf','gauss2mf','smf','zmf','psigmf','dsigmf','pimf','sigmf'};
                   if (strcmp (tipofuncaoPertinencia,'gaussmf'))
						a(l,k) = gaussmf(Xtreinamento(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
                   end
                   if(strcmp (tipofuncaoPertinencia,'trimf'))     
                        % funções de pertinência Triangulares.
                        a(l,k) = trimf(Xtreinamento(i,k), [rede.funcaoPertinencia(k,l).a rede.funcaoPertinencia(k,l).b rede.funcaoPertinencia(k,l).c]); % Funcao de ativacao Gaussiana
                   end
                   end
        end
        r=1;
        
        %Utiliza o neurônio conforme a escolha
        for j=1:rede.numeroNeuroniosFuzzy % Para cada Neurônio Fuzzy
                    if(strcmp (tipoNeuronio,'unineuron'))
						z(i,j) = unineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % Unineuron realiza a agregação do peso e da funçao de ativação
                    end
                    
                     if(strcmp (tipoNeuronio,'andneuron'))
						z(i,j) = andneuron(a(r,:), rede.neuronioFuzzy(j).w); % Andneuron realiza a agregação da entrada e do peso.
                     end
                     
                      if(strcmp (tipoNeuronio,'orneuron'))
						z(i,j) = orneuron(a(r,:), rede.neuronioFuzzy(j).w); % Orneuron realiza a agregação da entrada e do peso.
                      end
                      
                      if(strcmp (tipoNeuronio,'nullneuron'))
						z(i,j) = nullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % Nullneuron realiza a agregação da entrada e do peso.
                      end
                        if(strcmp (tipoNeuronio,'uninullneuron'))
						z(i,j) = uninullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2, rede.neuronioFuzzy(j).z); % Nullneuron realiza a agregação da entrada e do peso.
                        end
                       if(strcmp (tipoNeuronio,'nullunineuron'))
						z(i,j) = nullunineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2, rede.neuronioFuzzy(j).z); % Nullneuron realiza a agregação da entrada e do peso.
                       end
                      if(strcmp (tipoNeuronio,'2nullunineuron'))
						z(i,j) = twonullunineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2); % Nullunineuron realiza a agregação da entrada e do peso.
                      end
                      if(strcmp (tipoNeuronio,'2uninullneuron'))
						z(i,j) = twouninullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2); % Uninullneuron realiza a agregação da entrada e do peso.
                      end
                        r=r+1;
                        if(r>rede.numeroNeuroniosFuzzy) % para pegar todas as combinações das funções de ativação.
                            r=1;
                        end
        end
    end
    
    
    if (strcmp (primeiracamadaopcao,'anfis'))
        if(imprimeRules)
            [numerlinesNames numbercolumns]=size(a);
            [numberofRules sizerule] = size(rede.finalrule');
            for rulenumber=1:numberofRules
                regra=rede.finalrule(:,rulenumber);
                 for h=1:numbercolumns
                    n=num2str(h);
                    for x=1:numeroVariaveis
                    n2=num2str(x);
                    regra= strrep(regra(1,:),['in' n2 'mf' n],num2str(a(rulenumber,x))); %Substitui as palavras
                 end
                end
            rede.finalRuleNumerical(rulenumber)=regra;
            end
        end
    end
             
%    if (rede.numeroNeuroniosFuzzy >300) 
%     % Verificar a relevância do neurônio para o modelo e escolher os mais
%     % relevantes para a operação- Filtro de neurönios (Lc).
%    somaColunas=sum(z);
%    somaColunas=somaColunas';
%    [ordenados, indices]=sort(somaColunas , 'descend');
%    valorSelecionado=100;
%    indicesSelecionados=(indices(1:valorSelecionado,1));%Seleciona a quantidade de neurônios mais importantes.
%    z=(z(:,indicesSelecionados));%Seleção dos Neurônios pelo filtro Lc
%    end  
   

%% NORMALIZAÇÃO DOS DADOS
if (normalizarz)
 z = zscore(z);
 %z=z./ sum(z);
end     
  %Método Bolasso- Utilizado para escolher Neurônios mais significativos.
    %nbootstraps (m do artigo)- Número de Replicações bootstrap ex:[0,2,4,8,16,32,64,128,256]. 0 é lasso
    %lambda- Regularizador L1. O padrão é ser escolhido automaticamente pelo método de seleção do modelo. Ex: lambda = exp(-15:0.2:0);
    %consensusThreshold- Padrão =1. Usado para determinar quais variáveis para selecionar depois De todas as replicações de bootstrap terem sido executadas. 
    %Um valor de 0,9, por exemplo, indica Que as variáveis não-zero, pelo menos 90%
    % modelSelectionMethod
    if (regularizar)
        for m=1:numeroVariaveisY
           [ bests,bestWlsq,bestLambda,bestNbootstraps,allLambdas,allSelectedVars,allWlsq]  = bolasso(z,Ytreinamento(:,m),'nbootstraps',bt,'consensusThreshold',gamma, 'modelSelectionMethod','CV','plotResults',false);
          %[ bestSelectedVars,bestWlsq,bestLambda,bestNbootstraps,allLambdas,allSelectedVars,allWlsq]  = bolasso(z,Ytreinamento,'nbootstraps',64,'consensusThreshold',0.8, 'modelSelectionMethod','CV');
          %[ bestSelectedVars,bestWlsq1,bestLambda1,bestNbootstraps,allLambdas,allSelectedVars,allWlsq]  = bolasso(z1,Ytreinamento,'nbootstraps',512,'consensusThreshold',0.9, 'lambda',exp(-50:1:0));
          %[VariaveisSelecionadas, MelhoresW] = bolasso(z,Ytreinamento);
          %[selectedVars1, bestWlsq1] = bolasso(z,Ytreinamento, 'nbootstraps',512, 'consensusThreshold',0.9);
        bestSelectedVars=[bestSelectedVars,bests];
        end
    end
    bestSelectedVars=unique(bestSelectedVars);
if(isempty(bestSelectedVars)==0) 
 z=(z(:,bestSelectedVars));%Seleção dos Neurônios
  rede.a=(a(bestSelectedVars,:));
else
    rede.a=a;
end

% Atualização do Número de Neurônios
 rede.numeroNovosNeuroniosFuzzy=size(z,2);
 rede.numeroNovosNeuroniosFuzzy=rede.numeroNovosNeuroniosFuzzy+1;
  Q=eye(rede.numeroNovosNeuroniosFuzzy)*1000;
 if (strcmp (tipoNeuronioSaida,'raf'))
    %z = [ones(numeroPontos,1),z];;
 else
  %Bias
 z = [ones(numeroPontos,1),z];    
 end

 
  % Algoritmo de Aprendizagem - Extreme Leaning Machine
    
    % Pesos da Saida pela Pseudo-Inversa 
    %rede.v = pinv(z)*Ytreinamento;
    % Pesos da Saida least-squared error (LSE)
    if (strcmp (opcao,'multclass'))
        if(isempty(Yidt))
            rede.vm=[];
          Ytreinamento=Ytreinamento;  
        else
            rede.vm= pinv(z)*Yidt;
            Qm=eye(rede.numeroNovosNeuroniosFuzzy)*1;
            rede.Qm=Qm;
            rede.oldTrainingSamples=z;
            rede.oldOutputSamplesm=Yidt;
        end
    end    
    rede.v= pinv(z)*Ytreinamento;
    if (strcmp (opcao,'classification'))
    [valorClasseMaxima posicaoClasseMaxima]=max(rede.v);
    [valorClasseMinima posicaoClasseMinima]=min(rede.v);
%     rede.goldenv=[valorClasseMaxima;valorClasseMinima];
%     rede.funcaoPertinenciaMaximo=rede.funcaoPertinencia(:, posicaoClasseMaxima);
%     rede.funcaoPertinenciaMinimo=rede.funcaoPertinencia(:, posicaoClasseMinima);
%     rede.neuronioMaximo=rede.neuronioFuzzy(posicaoClasseMaxima);
%     rede.neuronioMinimo=rede.neuronioFuzzy(posicaoClasseMinima);
    rede.gv=[];
    end
    if (strcmp (opcao,'multclass'))
        
    end
    %J=Q*z'*(forgettinfactor+z*Q*z')^-1;
    Q=eye(rede.numeroNovosNeuroniosFuzzy)*1;
    rede.Q=Q;
    rede.oldTrainingSamples=z;
    rede.oldOutputSamples=Ytreinamento;
    % faster method 1
 %C=2^5; %fator C de regularizacao
 %rede.v=inv(eye(size(z,2))/C+z' * z) * z' * Ytreinamento;
  
 
 if (strcmp (primeiracamadaopcao,'anfis'))
     if(imprimeRules)
         [numerlinesNames numbercolumns]=size(a);
         [numerlinesNamesNames numbercolumnsNames]=size(membershipnames);
         [numberofRules sizerule] = size(rede.finalrule');
         for rulenumber=1:numberofRules
             regra=rede.finalRuleNumerical(:,rulenumber);
             for x=1:numbercolumns
                 T=unique(a(:,x));
                 [diferentMF linesrules] = size(T);
                 if(diferentMF==1)
                     T=[T(1);T(1)];
                 end
                 for h=1:numbercolumnsNames
                     regra= strrep(regra(1,:),num2str(T(h)),membershipnames{h}); %Substitui as palavras
                 end
             end
             rede.finalruleLogical(rulenumber)=regra;
             %rede.vnormalizado= (rede.v(rulenumber,:)-min(rede.v(rulenumber,:)))/(max(rede.v(rulenumber,:))-min(rede.v(rulenumber,:)));
         end
     end
  else
        fis.name = 'anfis';
        fis.type = 'sugeno';
        fis.andMethod = 'prod';
        fis.orMethod = 'max';
        fis.defuzzMethod = 'wtaver';
        fis.impMethod = 'prod';
        fis.aggMethod = 'max';
        range = [min(Xtreinamento,[],1)' max(Xtreinamento,[],1)'];
        [numerlinesNames numbercolumns]=size(rede.v);
          [numMFs numbercolumnsNames]=size(rede.a);
         numMFs=numMFs*ones(1, numbercolumnsNames);
        
%          if (strcmp (opcao,'multclass')&&(strcmp (primeiracamadaopcao,'sof')~=1))
         if (strcmp (opcao,'multclass'))    
         %valor=strcmp (primeiracamadaopcao,'sof');
             Ynum=bi2de(Ytreinamento);
             %Ynum=Ytreinamento;
         else
             Ynum=Ytreinamento;
         end
        dados = [Xtreinamento Ynum]; %une os dados
        inmftype= [];
        inmftype=tipofuncaoPertinencia;
        [tamA numbercolumnsNames]=size(rede.a);
         for i=1:numbercolumnsNames
      inmftype(i,:)=tipofuncaoPertinencia;
         end

        range = [min(dados,[],1)' max(dados,[],1)'];
        in_mf_param = genparam(dados, numMFs, inmftype);
        k=1;
        for i = 1:numbercolumnsNames,
            fis.input(i).name = ['input' num2str(i)];
            fis.input(i).range=range(i,:);
            for j=1:numMFs(i)
                MFType = deblank(inmftype(i, :));
                fis.input(i).mf(j).name = ['in' num2str(i) 'mf' num2str(j)];
                fis.input(i).mf(j).type = MFType;
                if strcmp(MFType,'gaussmf') | strcmp(MFType,'sigmf') ...
                        | strcmp(MFType,'smf'),
                    fis.input(i).mf(j).params= in_mf_param(k,1:2);
                elseif strcmp(MFType,'trimf') | strcmp(MFType,'gbellmf'),
                    fis.input(i).mf(j).params= in_mf_param(k,1:3);
                else
                    fis.input(i).mf(j).params= in_mf_param(k,1:4);
                end
                k=k+1;
            end
        end

        fis.output(1).name='output';
        fis.output(1).range=range(end,:);
        for i = 1:tamA,
            fis.output(1).mf(i).name=['out1mf', num2str(i)];
            fis.output(1).mf(i).type='constant';
            fis.output(1).mf(i).params=zeros(1, numbercolumns+1);
            fis.output(1).mf(i).params=[0];
        end
      
         rede.b=round(rede.a*10000)/10000;
         [linB colB]=size(rede.b); 
         Tf=[];
         for k=1:numbercolumnsNames
             T=unique(rede.b(:,k));
             T=sort(T' , 'ascend');
             [linT colT]=size(T);
             for n=colT:-1:1
                 for o=1:linB
                     if(rede.b(o,k)==T(n))
                         rede.b(o,k)=n;
                     end
                 end
             end
         end
     [linB colB]=size(rede.b);     
rule_list = rede.b;

rule_list = [rule_list (1:linB)' ones(linB, 1) ones(linB, 1)];
fis.rule=[];
if (imprimeRules)
fis=setfis(fis, 'rulelist', rule_list);        
rede.rules= showrule(fis); 
end 
end
 rede.z=z;
%Mostra os resultados da acurácia do treinamento.
fprintf('-------------------------------------------------------------------------\n')
 if (strcmp (opcao,'multclass'))
Ysaida = neuronioSaidaW(z, rede.vm,tipoNeuronioSaida); % Calcula as saidas do modelo usando neurônio cássico
 else
     Ysaida = neuronioSaidaW(z, rede.v,tipoNeuronioSaida); % Calcula as saidas do modelo usando neurônio cássico
 end
[sizeoutput sizecolumn]=size(Ysaida);
% if (strcmp (tipoNeuronioSaida,'relu'))
% Ysaida(Ysaida==0,:) = -1;
% end

if (strcmp (opcao,'regression')|| strcmp (opcao,'series') )
    e = Ytreinamento-Ysaida; % Calcula a diferenca entre a saida obtida e a saida esperada.
    erroQuadradoMedio = sqrt(sum(e.^2)/numeroPontos); % Calcula o Erro quadrado medio do treinamento
    fprintf('Mean square error: %.4f\n', erroQuadradoMedio); % Imprime na tela o erro quadrado medio.
    fprintf('Number of Original Fuzzy Neuronss: %2.2f%\n', rede.numeroNeuroniosFuzzy);
    PlotResults(Ytreinamento, Ysaida, 'Regression') 
    if(regularizar)
        fprintf('\nNumber of Fuzzy Neurons After Regularization: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
        end
else
    if (strcmp (opcao,'multclass'))
        [l,c]=max(Ysaida');
        Ysaida=c';
        Ysaida=Ysaida-1; % para pegar a posicao 0 que foi feita no inicio
% Ysaida=abs(Ysaida);
% Ysaida=round(Ysaida);
%          Ysaida(Ysaida>=1)=1;
%     Ysaida(Ysaida<1)=0;
     Ytreinamento=bi2de(Ytreinamento);
%     Ysaida=bi2de(Ysaida);
    end
     if (strcmp (opcao,'classification'))
    if(max(Ytreinamento)==1)
         Ysaida=sign(Ysaida);
    else
%     Ysaida=abs(Ysaida);
%     Ysaida=round(Ysaida);
    end
    
     end
    %C = confusionmat(Ysaida,Ytreinamento)
	acertoTreino = length(Ytreinamento(Ysaida==Ytreinamento) );%conta quantidade de acertos
    acuraciaTreino = (acertoTreino*100)/length(Ytreinamento); %Percentual de acerto
    rede.acuraciaTreino=acuraciaTreino;
    fprintf('Training Accuracy: %.2f\n', acuraciaTreino); % Imprime na tela o Percentual.
    fprintf('Number of Original Fuzzy Neurons: %2.2f%\n', rede.numeroNeuroniosFuzzy);
        if(regularizar)
        fprintf('\nNumber of Fuzzy Neurons After Regularization: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
        end
end
fprintf('\n-------------------------------------------------------------------------\n')
   

end