%=========================================================================%
% Baseado em F. Sun et al. / Uni-nullnorms and null-uninorms
% x- Entradas do Modelo
% y- Respostas do Modelo
% g- Elemento Identidade
% t- t-Norma
% s- s-Norma
% Saída - Uninorma dos dados apresentados
%=========================================================================%
function [ u2 ] = twouninullnorm(x,y,e,u) % 

if (x > e & x <= 1) &  (y > e & y <= 1) % if x, y pertence [0, g]
	u2 = 0;
elseif (x >= u & x <= e) &  (y >= u & y <= e)
	u2 = max(x,y);
elseif (x >= 0 & x < u & y >= u & y <= e) | (x >= u & x <= e & y >= 0 & y < u) | (x > 0 & x < u & y > 0 & y < u) 
    u2 = u;
	else
		u2 = min(x,y);
	end
end