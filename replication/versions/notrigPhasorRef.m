classdef notrigPhasorRef < nnet.layer.Layer & nnet.layer.Formattable
    % notrigPhasorRef  Autodiff reference of named version notrigPhasorGC (check only).
    %
    % Plain dlarray maths, no backward(): MATLAB differentiates it. Same model as
    % replication/variants/notrigPhasorGC/phaseAwareLSTMNotrigPhasorGC.m without
    % the cap, written step by step from the formulas, not from the fast code:
    %   G = clip5(W1 x + U h + b1),  P = clip5(W2 x + Q [Re u; Im u] + b2)
    %   rotations exp(i atan(P_f)), exp(i atan(P_i)); g = tanh(G_g) + i tanh(P_g)
    %   c = f exp(i th_f) c + i_g exp(i th_i) g,  h = o tanh(max(|c|, 1e-12))
    %   u = c / sqrt(|c|^2 + eps^2)
    % Used by replication/versions/checkNotrigPhasorGC.m.
    properties
        NumHiddenUnits
        OutputMode
        PhasorEps = 1e-2
    end
    properties (Learnable)
        W1
        W2
        U
        Q
        b1
        b2
    end
    properties (State)
        hiddenMagnitude
        hiddenPhase
        memoryReal
        memoryImaginary
    end
    methods
        function layer = notrigPhasorRef(numHiddenUnits, args)
            arguments
                numHiddenUnits
                args.Name = "";
                args.OutputMode = "sequence";
                args.PhasorEps = 1e-2;
                args.GradCap = Inf;            %#ok<INUSA> accepted for a common constructor call
            end
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name = args.Name;
            layer.OutputMode = args.OutputMode;
            layer.PhasorEps = args.PhasorEps;
        end
        function layer = initialize(layer, layout)
            H = layer.NumHiddenUnits;
            C = layout.Size(finddim(layout, "C"));
            if isempty(layer.W1), layer.W1 = initializeGlorot([4*H, C]); end
            if isempty(layer.W2), layer.W2 = initializeGlorot([4*H, C]); end
            if isempty(layer.U),  layer.U  = initializeOrthogonal([4*H, H]); end
            if isempty(layer.Q),  layer.Q  = initializeOrthogonal([4*H, 2*H]); end
            if isempty(layer.b1), layer.b1 = initializeUnitForgetGate(4, H); end
            if isempty(layer.b2), layer.b2 = initializeUnitForgetGate(4, H); end
        end
        function [Y, hS, phS, cRS, cIS] = predict(layer, X)
            H = layer.NumHiddenUnits;
            X = stripdims(X);                      % C x B x T
            [~, B, T] = size(X, 1:3);
            h = zeros(H, B, 'like', X); cR = h; cI = h;
            u = zeros(2*H, B, 'like', X);
            ys = cell(1, T);
            for t = 1:T
                x = X(:,:,t);
                G = clip5(layer.W1 * x + layer.U * h + layer.b1);
                P = clip5(layer.W2 * x + layer.Q * u + layer.b2);
                f  = sigmoid(G(1:H,:));      ig = sigmoid(G(H+1:2*H,:));
                gR = tanh(G(2*H+1:3*H,:));   o  = sigmoid(G(3*H+1:4*H,:));
                thf = atan(P(1:H,:)); thi = atan(P(H+1:2*H,:));
                gI = tanh(P(2*H+1:3*H,:));
                % complex products written out in real arithmetic
                aR = f .* (cR .* cos(thf) - cI .* sin(thf));
                aI = f .* (cR .* sin(thf) + cI .* cos(thf));
                bR = ig .* (gR .* cos(thi) - gI .* sin(thi));
                bI = ig .* (gR .* sin(thi) + gI .* cos(thi));
                cR = aR + bR; cI = aI + bI;
                rho2 = cR.^2 + cI.^2;
                h = o .* tanh(max(sqrt(rho2 + 0), 1e-12));
                nrm = sqrt(rho2 + layer.PhasorEps^2);
                u = [cR ./ nrm; cI ./ nrm];
                ys{t} = h;
            end
            if layer.OutputMode == "sequence"
                Y = dlarray(cat(3, ys{:}), 'CBT');
            else
                Y = dlarray(h, 'CB');
            end
            hS = h; phS = atan2(cI, cR); cRS = cR; cIS = cI;
        end
    end
end

function z = clip5(z)
z = min(max(z, -5), 5);
end
