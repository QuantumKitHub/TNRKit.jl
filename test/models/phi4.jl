using Test
using TNRKit
using TensorKit
using TensorKitSectors

model_temp_answer_string_phi4 = [
    (phi4_real(Trivial, 10, -1.0, 1.0), -1.0, 0.4241912271276211, "Real φ⁴ model with no symmetry"), # This is an approximation!
    (phi4_real(10, -1.0, 1.0), -1.0, 0.4232381701937374, "Real φ⁴ model with ℤ₂ symmetry"), # This is an approximation!
    (phi4_complex(Trivial, 6, -1.0, 1.0), -1.0, 0.06521335590568722, "Complex φ⁴ model with no symmetry"), # This is an approximation!
    (phi4_complex(U1Irrep, 6, -1.0, 1.0), -1.0, 0.07417180685580005, "Complex φ⁴ model with U(1) symmetry"), # This is an approximation!
    (phi4_complex(Z2Irrep ⊠ Z2Irrep, 6, -1.0, 1.0), -1.0, 0.07342057493736265, "Complex φ⁴ model with ℤ₂ × ℤ₂ symmetry"), # This is an approximation!
    (phi4_complex(CU1Irrep, 6, -1.0, 1.0), -1.0, 0.0741718618540963, "Complex φ⁴ model with CU(1) or O(2) symmetry"), # This is an approximation!
]

for (model, temp, answer, description) in model_temp_answer_string_phi4
    @testset "$(description)" begin
        scheme = TRG(model)
        data = run!(scheme, truncrank(16), maxiter(25))
        @test free_energy(data, temp) ≈ answer rtol = 1.0e-3
    end
end
