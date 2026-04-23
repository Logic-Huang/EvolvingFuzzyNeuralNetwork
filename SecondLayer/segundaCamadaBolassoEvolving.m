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


function [ rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolassoEvolving(Xtreinamento,Ytreinamento, rede, normalizarz, gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao, forgettinfactor, Yidts)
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
rede.na=rede.a;
rede.a=a;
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
%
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
if (strcmp (tipoNeuronioSaida,'raf'))
    %z = [ones(numeroPontos,1),z];;
else
    %Bias
    z = [ones(numeroPontos,1),z];
end
rede.nz=z;
rede.oldv=rede.v;
if(strcmp (opcao,'multclass'))
    if(isempty(rede.vm)==0)
    rede.oldvm=rede.vm;
    end
end
% Algoritmo de Aprendizagem - Extreme Leaning Machine

% Pesos da Saida pela Pseudo-Inversa
%rede.v = pinv(z)*Ytreinamento;
% Pesos da SaidaÇ Recursive least-squared error (LSE)
if(strcmp (opcao,'classification'))
[numeroPontosZ dimensionsZ]=size(z);
[numeroPontosQ, dimensionsQ]=size(rede.Q);
if(dimensionsZ~= dimensionsQ)
    rede.Q=eye(dimensionsZ)*1;
    if(dimensionsZ> dimensionsQ)
        for i=dimensionsQ:dimensionsZ-1
            rede.oldv=[rede.oldv; mean(rede.oldv)];
        end
    else
        if(dimensionsQ-dimensionsZ>1)
            rede.oldv=rede.oldv(2:dimensionsZ+1,:);
        else
            rede.oldv=rede.oldv(1:dimensionsQ-1,:);
        end
    end
end
end
if(strcmp (opcao,'multclass'))
    if(isempty(rede.vm)==0)
        [numeroPontosZ dimensionsZ]=size(z);
        [numeroPontosQm dimensionsQm]=size(rede.Qm);
        [numeroPontosVm dimensionsVm]=size(rede.oldv);
        if(dimensionsZ~= dimensionsQm)
            dif=dimensionsZ-dimensionsQm;
%             if (dif>0)
%                 for q=1:dif 
%                 newQm=[rede.Qm; ones(1,dimensionsQm)];
%                 end
            rede.Qm=eye(dimensionsZ)*1;
%             else
%                 dif=abs(dif);
%                for q=1:dif 
%               rede.Qm(1,:)=[]; 
%                end
%             end
            %rede.Qm=eye(dimensionsZ)*1;
%             newQm=[rede.Qm; rede.vm(dif,:)];
            [numeroPontosQm dimensionsQm]=size(rede.Qm);
            if(dimensionsZ> dimensionsQm)
                for i=dimensionsQm:dimensionsZ-1
                    rede.oldvm=[rede.oldvm; mean(rede.oldvm)];
                end
            else
                if(dimensionsQm-dimensionsZ>1)
                    rede.oldv=rede.oldv(2:dimensionsZ+1,:);
%                 else
%                     rede.oldv=rede.oldv(1:dimensionsQm-1,:);
                end
            end
        end
        Jm=rede.Qm*z'*(forgettinfactor+z*rede.Qm*z')^-1;
        Qm=(eye(rede.numeroNovosNeuroniosFuzzy)-Jm*z)*(forgettinfactor^-1)*rede.Qm;
        QmEvaluation=isnan(Qm);
        if(sum(QmEvaluation)>0)
            Qm=eye(rede.numeroNovosNeuroniosFuzzy)*1;
        end
        rede.Qm=Qm;
        [numeroPontosVM dimensionsVM]=size(rede.oldvm);
        [numeroPontosJM dimensionsJM]=size(Jm);
         [numeroPontosZ dimensionsZ]=size(z);
        [numeroPontosJM dimensionsJM]=size(Jm);
%         if(dimensionsVM~= dimensionsJM)
%             dimensionsJM
%             dimensionsVM
%         end
          if(numeroPontosVM~= dimensionsZ)
            dif=dimensionsZ-numeroPontosVM;
            if (dif>0)
            newvm=[rede.vm; rede.vm(dif,:)];
            rede.oldvm=newvm;
            else
              rede.oldvm(1,:)=[];  
            end
            
        end
        rede.vm=rede.oldvm+Jm*(Yidts-z*rede.oldvm);
        weightEvaluation=isnan(rede.vm);
if(sum(weightEvaluation)>0)
    rede.vm 
    Qm=eye(rede.numeroNovosNeuroniosFuzzy)*1;
            rede.Qm=Qm;
    rede.vm= pinv(rede.oldTrainingSamples)*rede.oldOutputSamplesm;
end
    end
end

if(strcmp (opcao,'classification'))
%J=z*rede.Q*(forgettinfactor+z'*z*rede.Q)^-1;
%J=J';
J=rede.Q*z'*(forgettinfactor+z*rede.Q*z')^-1;
Q=(eye(rede.numeroNovosNeuroniosFuzzy)-J*z)*(forgettinfactor^-1)*rede.Q;
rede.Q=Q;
rede.v=rede.oldv+J*(Ytreinamento-z*rede.oldv);
%rede.oldOutputSamples=[rede.oldOutputSamples; Ytreinamento];
weightEvaluation=isnan(rede.v);
if(sum(weightEvaluation)>0)
    
    [numeroPontos numeroVariaveis] = size(rede.StaticData2);
    z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada neurônio logico no treinamento
    a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação
    for i=1:numeroPontos
        for k=1:rede.numeroVariaveis
            for l=1:rede.numeroNeuroniosFuzzy
                % Calcula a Função Gaussiana com os dados de Treinamento
                % juntamente com o valor de sigma e de centro das
                % funções de pertinência Gaussiana.
                %mf_type = {'trapmf','gbellmf','trimf','gaussmf','gauss2mf','smf','zmf','psigmf','dsigmf','pimf','sigmf'};
                if (strcmp (tipofuncaoPertinencia,'gaussmf'))
                    a(l,k) = gaussmf(rede.StaticData2(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
                end
                if(strcmp (tipofuncaoPertinencia,'trimf'))
                    % funções de pertinência Triangulares.
                    a(l,k) = trimf(rede.StaticData2(i,k), [rede.funcaoPertinencia(k,l).a rede.funcaoPertinencia(k,l).b rede.funcaoPertinencia(k,l).c]); % Funcao de ativacao Gaussiana
                end
            end
        end
        r=1;
        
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
    rede.oldz=z;
    if (strcmp (opcao,'classification'))
    rede.StaticY(rede.StaticY==0,:) = -1;
    rede.StaticY(rede.StaticY==2,:) = -1;
    end
    rede.oldy=rede.StaticY;
    %rede.v= rede.oldTrainingSamples\rede.oldOutputSamples;
    rede.v= rede.oldz\rede.oldy;
    Q=eye(rede.numeroNovosNeuroniosFuzzy)*1;
    rede.Q=Q;
    rede.oldv=rede.v;
end
end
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
    if (strcmp (opcao,'classification')||strcmp (opcao,'multclass'))
    fis.name = 'anfis';
    fis.type = 'sugeno';
    fis.andMethod = 'prod';
    fis.orMethod = 'max';
    fis.defuzzMethod = 'wtaver';
    fis.impMethod = 'prod';
    fis.aggMethod = 'max';
    
    range = [min(rede.StaticData2,[],1)' max(rede.StaticData2,[],1)'];
    [numerlinesNames numbercolumns]=size(rede.v);
    [numMFs numbercolumnsNames]=size(rede.a);
    numMFs=numMFs*ones(1, numbercolumnsNames);
    if (strcmp (opcao,'multclass'))
        %Ynum=bi2de(Ytreinamento);
        StaticY=rede.StaticY;
        dados = [rede.StaticData2 StaticY]; %une os dados
    else
        Ynum=Ytreinamento;
        dados = [rede.StaticData2 rede.StaticY]; %une os dados
    end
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
    
    rede.nb=round(rede.a*10000)/10000;
    [linB colB]=size(rede.nb);
    Tf=[];
    for k=1:numbercolumnsNames
        T=unique(rede.nb(:,k));
        T=sort(T' , 'ascend');
        [linT colT]=size(T);
        for n=colT:-1:1
            for o=1:linB
                if(rede.nb(o,k)==T(n))
                    rede.nb(o,k)=n;
                end
            end
        end
    end
    [linB colB]=size(rede.nb);
    rule_list = rede.nb;
    
    rule_list = [rule_list (1:linB)' ones(linB, 1) ones(linB, 1)];
    fis.rule=[];
    fis=setfis(fis, 'rulelist', rule_list);
    
    rede.newrules= showrule(fis);
end
end
fprintf('Number of Evolving Fuzzy Neurons: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy);
if(strcmp (tipoNeuronio,'uninullneuron'))
    
    [linB colB]=size(rede.b);
    [linNB colNB]=size(rede.nb);
    rede.interpretation=[];
    if(linB==linNB)
        rede.numberNewRules=0;
        for n=1:linNB
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==1)
                        if(rede.neuronioFuzzy(n).z==1)
                            op='AND';
                        else
                            op='OR';
                        end
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                            if(rede.neuronioFuzzy(n).z==0)
                                op='OR';
                            else
                                op='AND';
                            end
                        else
                            op='AND';
                        end
                    end
                end
                
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==1)
                        if(rede.neuronioFuzzy(n).z==1)
                            op='AND';
                        else
                            op='OR';
                        end
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                            if(rede.neuronioFuzzy(n).z==0)
                                op='OR';
                            else
                                op='AND';
                            end
                        else
                            op='AND';
                        end
                    end
                end
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                C=((weighOld./weightNew)-1)*100;
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    else
        rede.numberNewRules=linNB-linB;
        nregras=min(linNB, linB);
        for n=1:nregras
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==1)
                        if(rede.neuronioFuzzy(n).z==1)
                            op='AND';
                        else
                            op='OR';
                        end
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                            if(rede.neuronioFuzzy(n).z==0)
                                op='OR';
                            else
                                op='AND';
                            end
                        else
                            op='AND';
                        end
                    end
                end
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                %                weighOld=rede.v(n+1,:);
                %                weightNew=rede.oldv(n+1,:);
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                C=((weighOld./weightNew)-1)*100;
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==1)
                        if(rede.neuronioFuzzy(n).z==1)
                            op='AND';
                        else
                            op='OR';
                        end
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                            if(rede.neuronioFuzzy(n).z==0)
                                op='OR';
                            else
                                op='AND';
                            end
                        else
                            op='AND';
                        end
                    end
                end
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    end
end

if(strcmp (tipoNeuronio,'2nullunineuron')&& (strcmp (opcao,'regression')==0))
    
    [linB colB]=size(rede.b);
    [linNB colNB]=size(rede.nb);
    rede.interpretation=[];
    if(linB==linNB)
        rede.numberNewRules=0;
        for n=1:linNB
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='OR';
                    else
                        op='AND';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='AND';
                        else
                            op='OR';
                        end
                    end
                end
                
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                 if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='OR';
                    else
                        op='AND';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='AND';
                        else
                            op='OR';
                        end
                    end
                end
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                C=((weighOld./weightNew)-1)*100;
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    else
        rede.numberNewRules=linNB-linB;
        nregras=min(linNB, linB);
        for n=1:nregras
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                 if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='OR';
                    else
                        op='AND';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='AND';
                        else
                            op='OR';
                        end
                    end
                end
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                %                weighOld=rede.v(n+1,:);
                %                weightNew=rede.oldv(n+1,:);
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                C=((weighOld./weightNew)-1)*100;
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='OR';
                    else
                        op='AND';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='AND';
                        else
                            op='OR';
                        end
                    end
                end
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    end
end

if(strcmp (tipoNeuronio,'2uninullneuron')&& (strcmp (opcao,'regression')==0))
    
    [linB colB]=size(rede.b);
    [linNB colNB]=size(rede.nb);
    rede.interpretation=[];
    if(linB==linNB)
        rede.numberNewRules=0;
        for n=1:linNB
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='AND';
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='OR';
                        else
                            op='AND';
                        end
                    end
                end
                
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                 if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='AND';
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='OR';
                        else
                            op='AND';
                        end
                    end
                end
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                [sl sc]=size(rede.funcaoPertinencia);
                [ol oc]=size(rede.oldfuncaoPertinencia);
                if(sc~=oc)
                    similarity=0;
                else
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                end
                %similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                C=((weighOld./weightNew)-1)*100;
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    else
        rede.numberNewRules=linNB-linB;
        nregras=min(linNB, linB);
        for n=1:nregras
            if(isequal(rede.b(n,:),rede.nb(n,:))) %compare difference between rules
                formatSpec = 'The Rule A did not change. Operator: B.';
                 if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='AND';
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='OR';
                        else
                            op='AND';
                        end
                    end
                end
                ruletext=strrep(formatSpec,'A',num2str(n));
                ruletext1=strrep(ruletext,'B',op);
                rede.interpretation=str2mat(rede.interpretation,ruletext1);
            else
                totalChanges=0;
                for m=1:colNB
                    if(isequal(rede.b(n,m),rede.nb(n,m)))
                    else
                        totalChanges=totalChanges+1;
                    end
                end
                %                weighOld=rede.v(n+1,:);
                %                weightNew=rede.oldv(n+1,:);
                weighOld=rede.v(n,:);
                weightNew=rede.oldv(n,:);
                C=((weighOld./weightNew)-1)*100;
                if(rede.neuronioFuzzy(n).g==0)
                    if(rede.neuronioFuzzy(n).g2==0)
                            op='AND';
                    else
                        op='OR';
                    end
                else
                    if(rede.neuronioFuzzy(n).g==1)
                        if(rede.neuronioFuzzy(n).g2==0)
                                op='OR';
                        else
                            op='AND';
                        end
                    end
                end
              [sl sc]=size(rede.funcaoPertinencia);
                [ol oc]=size(rede.oldfuncaoPertinencia);
                if(sc~=oc)
                    similarity=0;
                else
                similarity=calculate_rule_similarity ([rede.funcaoPertinencia(:,n).centro; rede.oldfuncaoPertinencia(:,n).centro], [rede.funcaoPertinencia(:,n).sigma; rede.oldfuncaoPertinencia(:,n).sigma], 1, 2, 0, 0, 0);
                end
                %similarity2=1/(1+sqrt(geometricDistance(rede.funcaoPertinencia, rede.oldfuncaoPertinencia, n))); %Eq. (5) Paper
                formatSpec = 'The Rule A did change with B membership functions and this impacts: C % in the probability in each class. Operator: D. The Similarity: E.';
                ruletext1=strrep(formatSpec,'A',num2str(n));
                ruletext2=strrep(ruletext1,'B',num2str(totalChanges));
                ruletext3=strrep(ruletext2,'C',num2str(C));
                ruletext4=strrep(ruletext3,'D',op);
                ruletext5=strrep(ruletext4,'E',num2str(similarity));
                rede.interpretation=str2mat(rede.interpretation,ruletext5);
            end
        end
    end
end
end