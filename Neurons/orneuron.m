%=========================================================================%
% OrNeuron
% x- Entradas do Modelo (a)
% w- Pesos Correspondentes (aleatorios)
% %t-norma (Produto) T(a, b) = ab
%=========================================================================%


function [ y ] = orneuron(x,w)
m=length(x); % m é o número de entradas
%  Os sinais de entrada (a) são combinados individualmente com os pesos (w)
for i=1:m
   h(i) = tNorma(x(i), w(i)); 
end

y = probor(h'); % Prob Sum.