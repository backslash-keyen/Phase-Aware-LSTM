classdef phasedLSTMFast < nnet.layer.Layer & nnet.layer.Formattable
    % Fused phasedLSTM (the Nov 2025 Phased LSTM of phasedBase) with a hand-written
    % forward and backward, for speed. Same maths, learnables, states, init and IO
    % contract as phasedLSTM.m:
    %   G = W1*x_t + b1 + U*h;  i,f,o = sigmoid, g = tanh (rows [i;f;g;o])
    %   c' = f.*c + i.*g;  h' = o.*tanh(c')
    %   c = k.*c' + (1-k).*c;  h = k.*h' + (1-k).*h      (k = Nov 2025 time gate)
    % The time gate is built from extractdata(tau, shi) in phasedLSTM, so tau and
    % shi get zero gradient there and here (only L2 weight decay moves them).
    % The gate for all T steps is computed at once, elementwise as phasedLSTM does
    % it per step. The forward keeps the gates and states; backward is BPTT.

    properties
        NumHiddenUnits
        OutputMode
        Ron (1,1) double = 0.05
        LeakAlpha (1,1) double = 1e-3
        DefaultLeakAlpha (1,1) double = 1e-3
    end

    properties (Learnable)
        W1   % [4H, inputSize]
        U    % [4H, H]
        b1   % [4H, 1]
        tau  % [H, 1]
        shi  % [H, 1]
    end

    properties (State)
        hiddenMagnitude
        hiddenPhase
        memoryReal
        memoryImaginary
    end

    methods
        function layer = phasedLSTMFast(numHiddenUnits, args)
            arguments
                numHiddenUnits
                args.Name = ""
                args.OutputMode = "sequence"
                args.Ron (1,1) double = 0.01
                args.LeakAlpha (1,1) double = 0
            end
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name = args.Name;
            layer.OutputMode = args.OutputMode;
            layer.Ron = args.Ron;
            layer.LeakAlpha = args.LeakAlpha;
            layer.DefaultLeakAlpha = args.LeakAlpha;
            layer.Description = "Phased-LSTM fused (" + numHiddenUnits + " units)";
        end

        function layer = initialize(layer, layout)
            % identical to phasedLSTM.initialize (same random draws in the same order)
            H = layer.NumHiddenUnits;
            inDim = layout.Size(finddim(layout, "C"));
            if isempty(layer.W1), layer.W1 = initializeGlorot([4*H, inDim]); end
            if isempty(layer.U),  layer.U  = initializeOrthogonal([4*H, H]); end
            if isempty(layer.b1), layer.b1 = initializeUnitForgetGate(4, H); end
            if isempty(layer.tau)
                u = rand(H,1,"like",layer.W1) * 1.0;
                layer.tau = exp(u);
            end
            if isempty(layer.shi)
                r = rand(H,1,"like",layer.W1);
                layer.shi = r .* layer.tau;
            end
            if isempty(layer.hiddenMagnitude), layer.hiddenMagnitude = zeros(H,1,"like",layer.W1); end
            if isempty(layer.hiddenPhase),     layer.hiddenPhase     = zeros(H,1,"like",layer.W1); end
            if isempty(layer.memoryReal),      layer.memoryReal      = zeros(H,1,"like",layer.W1); end
            if isempty(layer.memoryImaginary), layer.memoryImaginary = zeros(H,1,"like",layer.W1); end
            if canUseGPU
                layer.W1 = gpuArray(layer.W1); layer.U = gpuArray(layer.U); layer.b1 = gpuArray(layer.b1);
                layer.tau = gpuArray(layer.tau); layer.shi = gpuArray(layer.shi);
                layer.hiddenMagnitude = gpuArray(layer.hiddenMagnitude);
                layer.hiddenPhase     = gpuArray(layer.hiddenPhase);
                layer.memoryReal      = gpuArray(layer.memoryReal);
                layer.memoryImaginary = gpuArray(layer.memoryImaginary);
            end
        end

        function [Y, hS, phS, cRS, cIS] = predict(layer, X)
            [Y, hS, phS, cRS, cIS] = layer.run(X, false);
        end

        function [Y, hS, phS, cRS, cIS, memory] = forward(layer, X)
            [Y, hS, phS, cRS, cIS, memory] = layer.run(X, true);
        end

        function varargout = backward(layer, X, varargin)
            % backward(layer, X, Y, dLdY, memory)
            % backward(layer, X, Y, dLdY, dLdS1..dLdS4, memory)
            % backward(layer, X, Y, S1..S4, dLdY, dLdS1..dLdS4, memory)
            % Returns dLdX, dLdW1, dLdU, dLdb1, dLdtau (0), dLdshi (0), then zeros
            % for any state-input derivatives (states start at zero every call).
            memory = varargin{end};
            rest   = varargin(1:end-1);
            dS     = {[], [], [], []};
            switch numel(rest)
                case 2,  dLdY = rest{2};
                case 6,  dLdY = rest{2}; dS = rest(3:6);
                case 10, dLdY = rest{6}; dS = rest(7:10);
                otherwise
                    error('phasedLSTMFast:backwardSyntax', 'Unexpected backward call with %d arguments.', nargin);
            end
            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            [C, B, T] = size(Xd, 1:3);
            W1 = raw(layer.W1); U = raw(layer.U);
            I = memory.I; F = memory.F; Gc = memory.Gc; O = memory.O;
            Cs = memory.C; Hs = memory.H; Cp = memory.Cp; K = memory.K;
            if layer.OutputMode == "sequence"
                dY = raw(stripdims(dLdY));
            else
                dY = zeros(H, B, T, 'like', Cs);
            end
            dh = zerosIfEmpty(dS{1}, H, B, Cs);
            dc = zerosIfEmpty(dS{3}, H, B, Cs);
            dGs = zeros(4*H, B, T, 'like', Cs);
            Ut = U.';
            for t = T:-1:1
                k   = K(:, t);  km = 1 - k;
                dhT = dY(:,:,t) + dh;
                dhp = k .* dhT;
                dcp = k .* dc;
                tc  = tanh(Cp(:,:,t));
                o   = O(:,:,t); i = I(:,:,t); f = F(:,:,t); g = Gc(:,:,t);
                dO  = dhp .* tc;
                dcp = dcp + dhp .* o .* (1 - tc.^2);
                cprev = Cs(:,:,t);
                dG = [dcp .* g .* i .* (1 - i); ...
                      dcp .* cprev .* f .* (1 - f); ...
                      dcp .* i .* (1 - g.^2); ...
                      dO .* o .* (1 - o)];
                dGs(:,:,t) = dG;
                dc = km .* dc + dcp .* f;
                dh = km .* dhT + Ut * dG;
            end
            dG2 = reshape(dGs, 4*H, B*T);
            dW1 = dG2 * reshape(Xd, C, B*T).';
            dU  = dG2 * reshape(Hs(:,:,1:T), H, B*T).';
            db1 = sum(dG2, 2);
            dX  = pagemtimes(W1.', dGs);
            tau = raw(layer.tau);
            out = {dX, dW1, dU, db1, zeros(size(tau), 'like', tau), zeros(size(tau), 'like', tau)};
            for q = numel(out)+1:nargout
                out{q} = zeros(H, B, 'like', Cs);
            end
            varargout = wrapGrads(out(1:nargout), X);
        end
    end

    methods (Access = private)
        function [Y, hS, phS, cRS, cIS, memory] = run(layer, X, keep)
            H  = layer.NumHiddenUnits;
            Xd = raw(stripdims(dlarray(X, 'CBT')));
            [~, B, T] = size(Xd, 1:3);
            W1 = raw(layer.W1); U = raw(layer.U); b1 = raw(layer.b1);
            tau = raw(layer.tau);
            WX = pagemtimes(W1, Xd) + b1;                 % [4H B T]
            K  = timeGate(layer, tau, raw(layer.shi), T); % [H T]
            i1 = 1:H; i2 = H+1:2*H; i3 = 2*H+1:3*H; i4 = 3*H+1:4*H;
            h = zeros(H, B, 'like', tau);
            c = zeros(H, B, 'like', tau);
            Y = zeros(H, B, T, 'like', tau);
            if keep
                I = zeros(H, B, T, 'like', tau); F = I; Gc = I; O = I; Cp = I;
                Cs = zeros(H, B, T+1, 'like', tau); Hs = Cs;
            end
            seq = layer.OutputMode == "sequence";
            for t = 1:T
                G = WX(:,:,t) + U * h;
                i = sigmoid1(G(i1,:)); f = sigmoid1(G(i2,:));
                g = tanh(G(i3,:));     o = sigmoid1(G(i4,:));
                cp = f .* c + i .* g;
                hp = o .* tanh(cp);
                k = K(:, t);
                cn = k .* cp + (1 - k) .* c;
                hn = k .* hp + (1 - k) .* h;
                if keep
                    I(:,:,t) = i; F(:,:,t) = f; Gc(:,:,t) = g; O(:,:,t) = o; Cp(:,:,t) = cp;
                    Cs(:,:,t+1) = cn; Hs(:,:,t+1) = hn;
                end
                c = cn; h = hn;
                if seq, Y(:,:,t) = h; end
            end
            Y   = dlarray(Y, 'CBT');
            hS  = dlarray(h);
            phS = dlarray(zeros(H, B, 'like', tau));
            cRS = dlarray(c);
            cIS = dlarray(zeros(H, B, 'like', tau));
            if keep
                memory = struct('I', I, 'F', F, 'Gc', Gc, 'O', O, 'Cp', Cp, 'C', Cs, 'H', Hs, 'K', K);
            else
                memory = [];
            end
        end

        function K = timeGate(layer, tau, shi, T)
            % phasedLSTM.computeTimeGate for t = 1..T at once (same elementwise ops)
            onev = ones(1, 'like', tau);
            tt   = cast(1:T, 'like', tau);              % [1 T]
            phi  = mod((tt - shi) ./ tau, onev);        % [H T]
            ron  = layer.Ron;
            half = 0.1 * ron;
            K  = zeros(size(phi), 'like', tau);
            m1 = (phi < half);
            m2 = (~m1) & (phi < ron);
            K(m1) = phi(m1) / ron;
            K(m2) = 3 - phi(m2) / ron;
            m3 = ~(m1 | m2);
            K(m3) = layer.LeakAlpha * phi(m3);
        end
    end
end

function y = sigmoid1(x)
% the same expression dlarray sigmoid evaluates
y = 1 ./ (1 + exp(-x));
end

function v = raw(v)
if isa(v, 'dlarray'), v = extractdata(v); end
end

function out = wrapGrads(out, X)
% trainNetwork's legacy custom-layer path calls extractdata on every output of
% backward(), so return dlarrays; dLdX keeps the format of X.
for k = 1:numel(out)
    if isa(out{k}, 'dlarray'), continue; end
    if k == 1 && isa(X, 'dlarray') && ~isempty(dims(X))
        out{k} = dlarray(out{k}, dims(X));
    else
        out{k} = dlarray(out{k});
    end
end
end

function z = zerosIfEmpty(v, H, B, likeThis)
if isempty(v)
    z = zeros(H, B, 'like', likeThis);
else
    z = raw(stripdims(dlarray(v)));
end
end

function X = initializeGlorot(sz)
fanIn = sz(2); fanOut = sz(1);
limit = sqrt(6/(fanIn+fanOut));
X = (rand(sz,'single')*2 - 1) * limit;
end

function X = initializeOrthogonal(sz)
A = randn(sz,'single');
[U,~,V] = svd(A,'econ');
X = single(U * V');
end

function b = initializeUnitForgetGate(numGates, H)
b = zeros(numGates*H,1,'single');
b((H+1):(2*H)) = 1.0;
end
