%=========================================================================%
% AndNeuron
% x- Entradas do Modelo
% w- Pesos Correspondentes
% s-Norma- %( Soma Probabilística) S(a, b) = a + b -ab
%=========================================================================%


function [ y ] = andneuron(x,w)
m=length(x); % m é o número de entradas
%  Os sinais de entrada (a) são combinados individualmente com os pesos (w)
for i=1:m
   h(i) = sNorma(x(i), w(i)); 
end

y = prod(h); % Produto como saída final