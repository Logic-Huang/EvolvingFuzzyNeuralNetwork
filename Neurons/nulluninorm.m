%=========================================================================%
% Baseado em F. Sun et al. / Uni-nullnorms and null-uninorms
% x- Entradas do Modelo
% y- Respostas do Modelo
% g- Elemento Identidade
% t- t-Norma
% s- s-Norma
% Saída - Uninorma dos dados apresentados
%=========================================================================%
function [ u2 ] = nulluninorm(x,y,g1, g2, z) % 

if (x <= z && y < z) 
	u2 = z*nullnorma(x/z, y/z, g1/z); 
elseif (x > z && y >= z) 
	u2 = z + (1-z)*nullnorma((x-z)/(1-z), (y-z)/(1-z),(g2-z)/(1-z)); 
elseif (x <= z && y < z && x<=g2 && y<=g2)
	u2 = z; %
elseif (x ==1 || y == 1) 
	u2 = 1;
elseif (x > 1 || y > 1) 
        u2 = 1;
else 
		u2 = max(x,y);
end