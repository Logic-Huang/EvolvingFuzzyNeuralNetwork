function H=activationNeuron(x,w,ActivationFunction) % activation function
[numeroPontos numeroVariaveis] = size(x);
tempH=x*w;
switch lower(ActivationFunction)
    case {'linear'}
        H=x*w;
    case {'sig','sigmoid'}
        %%%%%%%% Sigmoid
        %tempH=tempH/max(max(abs(tempH)));
        H = 1 ./ (1 + exp(-tempH));
    case {'sin','sine'}
        %%%%%%%% Sine
        H = sin(tempH);    
    case {'hardlim'}
        %%%%%%%% Hard Limit
        H = double(hardlim(tempH));
       % hl= sum(diag(H'*H))
    case {'tribas'}
        %%%%%%%% Triangular basis function
        H = tribas(tempH);
    case {'radbas'}
        %%%%%%%% Radial basis function
        H = radbas(tempH);
     case {'gauss'}
        %%%%%%%% Gauss
         x=x/max(max(abs(x)));
         G=[ones(numeroVariaveis,1)*sum(x.*x,1)-2*w*x+sum(w.*w,2)*ind];
        H = exp(-G/2); 
	 case 'relu'
        H=max(0,tempH);
	case 'leakyrelu'
		alfa=0.01 *tempH;
        H=max(alfa,tempH);
     case 'elu'
		alfa=0.01 *(1 - exp(tempH));
        H=max(alfa,tempH);
       
    case 'soft-max'
        H=x*w;
     case {'raf'}
        %%%%%%%% 
        for i=1:numeroVariaveis
            InputWeighte(i,:)=w(i,:)/norm(w(i,:));
        end
        for j=1:numeroPontos
            Pe(j,:)=x(j,:)/norm(x(j,:));
        end
        ind=ones(1,numeroVariaveis);
        BiasofHiddenNeurons=rand(numeroVariaveis,1);
        G=[(ones(numeroPontos,1)-Pe*InputWeighte)].*[ind*BiasofHiddenNeurons];
        G=2*G/max(max(abs(G)));
        H = exp(-G);
        H(H>1,:) = 1;
        H(H<1,:) = -1;
		%H=sum(diag(K'*K));		
        %%%%%%%% More activation functions can be added here                
end
end