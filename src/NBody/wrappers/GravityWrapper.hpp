/*
 * IPPL Barnes-Hut
 * 
 * Copyright (c) 2026 CSCS, ETH Zurich
 *               2026 PSI, Villigen
 * 
 * Please refer to the LICENSE file in the root directory
 * SPDX-License-Identifier: GPL-3.0
 */

/*! @file
 * @brief Gravity wrapper vendored from sphexa
 * 
 * @author Timo Schwab, <tischwab@ethz.ch>
 */
#pragma once

// Local adaptations for the IPPL fork:
//   - namespace ippl::nbody (was sphexa)
//   - scalar types derived via std::declval (our container/DataType is not
//     default-constructible — it owns a cstone::Domain)
//   - setEwaldSettings() so the BH solver can pass numShells / Ewald params
//   - the per-step MPI stats printout + stack-exhaustion guard live in the
//     solver (NBodySolver), not here; the holders stay pure-compute
//
// MultipoleHolderCpu / MultipoleHolderGpu present an identical
// computeSpatialGroups / upsweep / traverse / readStats interface. The BH solver
// selects between them with std::conditional_t<HaveGpu<Acc>, Gpu, Cpu>, exactly
// like NbodyProp does upstream.

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cstone/domain/domain.hpp"
#include "ryoanji/interface/ewald.cuh"
#include "ryoanji/interface/global_multipole.hpp"
#include "ryoanji/interface/heaviside_holder.cuh"
#include "ryoanji/interface/multipole_holder.cuh"
#include "ryoanji/nbody/ewald.hpp"
#include "ryoanji/nbody/traversal_cpu.hpp"

namespace ippl::nbody {

// ryoanji's Ewald summation exists for CartesianQuadrupole only: the GPU kernels are not
// instantiated for other types (link error) and the header-only CPU version would silently
// ignore a dipole. Both multipole types are util::array<T, N> aliases, so is_same works.
template <class MType>
inline constexpr bool kHasEwald =
    std::is_same_v<MType, ryoanji::CartesianQuadrupole<typename MType::value_type>>;

// Periodic boxes. Three periodic axes: replica shells plus ryoanji's Ewald sum (3D lattice). One
// periodic axis (a line of copies, e.g. a bunch train along z): the replica shells -numShells..numShells
// along that axis alone; no Ewald term is needed because the fields of the copies +k and -k cancel to
// O(1/k^3), so the truncated sum converges absolutely (the potential does not, and is meaningless there).
// Two periodic axes (a sheet of copies) are not supported.
enum class Periodicity { None, Line, Lattice };

template <class T>
Periodicity periodicity(const cstone::Box<T>& box) {
    constexpr auto pbc = cstone::BoundaryType::periodic;
    const int n = int(box.boundaryX() == pbc) + int(box.boundaryY() == pbc) + int(box.boundaryZ() == pbc);
    if (n == 2) {
        throw std::runtime_error(
            "Barnes-Hut: boxes periodic along two axes are not supported (one axis: replica "
            "sum, three axes: Ewald).");
    }
    return n == 0 ? Periodicity::None : n == 1 ? Periodicity::Line : Periodicity::Lattice;
}

[[noreturn]] inline void throwNoEwald() {
    throw std::runtime_error(
        "Barnes-Hut: periodic boxes need Ewald summation, which exists only for quadrupole "
        "multipoles (MultipoleOrder::Quadrupole).");
}

template <class MType, class DomainType, class DataType>
class MultipoleHolderCpu {
    using Ta = typename std::decay_t<decltype(std::declval<DataType>().ax)>::value_type;
    using Tu = typename std::decay_t<decltype(std::declval<DataType>().x)>::value_type;

public:
    MultipoleHolderCpu() = default;

    void setEwaldSettings(const ryoanji::EwaldSettings& s) { ewaldSettings_ = s; }

    cstone::GroupView computeSpatialGroups(const DataType& /*d*/, const DomainType& domain) {
        return {.firstBody  = domain.startIndex(),
                .lastBody   = domain.endIndex(),
                .numGroups  = 0,
                .groupStart = nullptr,
                .groupEnd   = nullptr};
    }

    void upsweep(const DataType& d, const DomainType& domain) {
        const auto& focusTree = domain.focusTree();
        reallocate(multipoles_, focusTree.octreeViewAcc().numNodes, 1.05);
        ryoanji::computeMultipoles(d.x.data(), d.y.data(), d.z.data(), d.m.data(),
                                   domain.globalTree(), domain.focusTree(),
                                   domain.layout().data(), multipoles_.data());
    }

    void traverse(cstone::GroupView /*grp*/, DataType& d, const DomainType& domain) {
        const auto& focusTree = domain.focusTree();
        const auto  octree    = focusTree.octreeViewAcc();
        const auto&       box       = domain.box();
        const Periodicity pbc       = periodicity(box);
        const bool        useEwald  = pbc == Periodicity::Lattice;
        const int         numShells = pbc == Periodicity::None ? 0 : ewaldSettings_.numReplicaShells;

        d.egrav = 0;
        ryoanji::computeGravity(octree.childOffsets, octree.parents, octree.internalToLeaf,
                                focusTree.expansionCentersAcc().data(), multipoles_.data(),
                                domain.layout().data(), domain.startCell(), domain.endCell(),
                                d.x.data(), d.y.data(), d.z.data(), d.h.data(), d.m.data(),
                                domain.box(), d.g, d.ugrav.data(), d.ax.data(), d.ay.data(),
                                d.az.data(), &d.egrav, numShells);

        if constexpr (kHasEwald<MType>) {
            if (useEwald) {
                ryoanji::computeGravityEwald(makeVec3(focusTree.expansionCentersAcc()[0]),
                                             multipoles_.front(), domain.startIndex(),
                                             domain.endIndex(), d.x.data(), d.y.data(),
                                             d.z.data(), d.m.data(), box, d.g, d.ugrav.data(),
                                             d.ax.data(), d.ay.data(), d.az.data(), &d.egrav,
                                             ewaldSettings_);
            }
        } else if (useEwald) {
            throwNoEwald();
        }
    }

    util::array<uint64_t, 5> readStats() const { return {0, 0, 0, 0, 0}; }
    uint64_t retriedGroups() const { return 0; }
    uint64_t remoteEvents() const { return 0; }

    const MType* multipoles() const { return multipoles_.data(); }

private:
    std::vector<MType>     multipoles_;
    ryoanji::EwaldSettings ewaldSettings_;
};

template <class MType, class DomainType, class DataType>
class MultipoleHolderGpu {
    using KeyType = typename DataType::KeyType;
    using Tc      = typename std::decay_t<decltype(std::declval<DataType>().x)>::value_type;
    using Th      = typename std::decay_t<decltype(std::declval<DataType>().h)>::value_type;
    using Tm      = typename std::decay_t<decltype(std::declval<DataType>().m)>::value_type;
    using Ta      = typename std::decay_t<decltype(std::declval<DataType>().ax)>::value_type;
    using Tf      = typename DomainType::RealType;

public:
    MultipoleHolderGpu() = default;

    void setEwaldSettings(const ryoanji::EwaldSettings& s) { ewaldSettings_ = s; }

    cstone::GroupView computeSpatialGroups(const DataType& d, const DomainType& domain) {
        // No h (nullptr): cstone splits groups at min(tolFactor * leaf edge, 2h), an SPH criterion.
        // With h ~ one particle spacing (BH softening) groups shattered into a few particles, each
        // costing a warp tile and a tree walk. The leaf term alone keeps groups compact.
        return mHolder_.computeSpatialGroups(domain.startIndex(), domain.endIndex(), rawPtr(d.x),
                                             rawPtr(d.y), rawPtr(d.z),
                                             static_cast<const Th*>(nullptr), domain.focusTree(),
                                             domain.layout().data(), domain.box());
    }

    void upsweep(const DataType& d, const DomainType& domain) {
        const auto& focusTree = domain.focusTree();
        mHolder_.upsweep(rawPtr(d.x), rawPtr(d.y), rawPtr(d.z), rawPtr(d.m), domain.globalTree(),
                         focusTree, domain.layout().data());
    }

    void traverse(cstone::GroupView grp, DataType& d, const DomainType& domain) {
        const auto&       box       = domain.box();
        const Periodicity pbc       = periodicity(box);
        const bool        useEwald  = pbc == Periodicity::Lattice;
        const int         numShells = pbc == Periodicity::None ? 0 : ewaldSettings_.numReplicaShells;

        d.egrav = mHolder_.compute(grp, rawPtr(d.x), rawPtr(d.y), rawPtr(d.z), rawPtr(d.m),
                                   rawPtr(d.h), d.g, numShells, domain.box(), rawPtr(d.ugrav),
                                   rawPtr(d.ax), rawPtr(d.ay), rawPtr(d.az));

        if constexpr (kHasEwald<MType>) {
            if (useEwald) {
                ryoanji::Vec4<Tf> rootCenter;
                cstone::memcpyD2HAsync(domain.exec(), domain.focusTree().expansionCentersAcc().data(), 1,
                                       &rootCenter);
                MType rootM;
                cstone::memcpyD2HAsync(domain.exec(), mHolder_.deviceMultipoles(), 1, &rootM);
                cstone::syncGpu(domain.exec());

                computeGravityEwaldGpu(makeVec3(rootCenter), rootM, grp, rawPtr(d.x), rawPtr(d.y),
                                       rawPtr(d.z), rawPtr(d.m), box, d.g, rawPtr(d.ugrav),
                                       rawPtr(d.ax), rawPtr(d.ay), rawPtr(d.az), &d.egrav,
                                       ewaldSettings_);
            }
        } else if (useEwald) {
            throwNoEwald();
        }
    }

    //! @brief return numP2P, maxP2P, numM2P, maxM2P, maxStack stats
    util::array<uint64_t, 5> readStats() const { return mHolder_.readStats(); }
    uint64_t retriedGroups() const { return mHolder_.retriedGroups(); }
    //! @brief remote leaves applied as multipoles although they failed the MAC (diagnostic)
    uint64_t remoteEvents() const { return mHolder_.remoteApproximations(); }

    const MType* deviceMultipoles() const { return mHolder_.deviceMultipoles(); }

private:
    ryoanji::MultipoleHolder<Tc, Th, Tm, Ta, Tf, KeyType, MType> mHolder_;
    ryoanji::EwaldSettings                                       ewaldSettings_;
};

// Sources with per-particle velocities (MultipoleOrder::Heaviside, GPU only): the source
// rapidity relative to the frame is d.w; the traversal writes E~ to (ax, ay, az) and the
// second channel to (cx, cy). Periodic boxes are not supported.
template <class DomainType, class DataType>
class HeavisideHolderGpu {
    using KeyType = typename DataType::KeyType;
    using Tc      = typename std::decay_t<decltype(std::declval<DataType>().x)>::value_type;
    using Th      = typename std::decay_t<decltype(std::declval<DataType>().h)>::value_type;
    using Tm      = typename std::decay_t<decltype(std::declval<DataType>().m)>::value_type;
    using Ta      = typename std::decay_t<decltype(std::declval<DataType>().ax)>::value_type;
    using Tf      = typename DomainType::RealType;

public:
    using Params = ryoanji::HeavisideParams<Tf>;

    void setEwaldSettings(const ryoanji::EwaldSettings&) {}
    void setHeavisideParams(const Params& p) { params_ = p; }

    cstone::GroupView computeSpatialGroups(const DataType& d, const DomainType& domain) {
        return mHolder_.computeSpatialGroups(domain.startIndex(), domain.endIndex(), rawPtr(d.x),
                                             rawPtr(d.y), rawPtr(d.z), domain.focusTree(),
                                             domain.layout().data(), domain.box());
    }

    void upsweep(const DataType& d, const DomainType& domain) {
        mHolder_.upsweep(rawPtr(d.x), rawPtr(d.y), rawPtr(d.z), rawPtr(d.m), rawPtr(d.w),
                         domain.globalTree(), domain.focusTree(), domain.layout().data(), params_);
    }

    void traverse(cstone::GroupView grp, DataType& d, const DomainType& domain) {
        if (periodicity(domain.box()) != Periodicity::None) {
            throw std::runtime_error("Barnes-Hut: per-particle velocities (Heaviside multipoles) "
                                     "support open boxes only.");
        }
        mHolder_.compute(grp, rawPtr(d.x), rawPtr(d.y), rawPtr(d.z), rawPtr(d.m), rawPtr(d.h),
                         rawPtr(d.w), d.g, rawPtr(d.ax), rawPtr(d.ay), rawPtr(d.az), rawPtr(d.cx),
                         rawPtr(d.cy));
        d.egrav = 0;
        const auto s   = mHolder_.readStats();
        stats_         = {s[0], s[1], s[2], s[3], s[4]};
        remoteRetried_ = s[5];
    }

    //! @brief return numP2P, maxP2P, numM2P, maxM2P, maxStack stats of the last traverse
    util::array<uint64_t, 5> readStats() const { return stats_; }
    //! @brief group traversals split and repeated because a remote leaf failed the MAC
    uint64_t remoteEvents() const { return remoteRetried_; }
    uint64_t retriedGroups() const { return mHolder_.retriedGroups(); }

private:
    ryoanji::HeavisideHolder<Tc, Th, Tm, Ta, Tf, KeyType> mHolder_;
    Params                                                params_;
    util::array<uint64_t, 5>                              stats_{0, 0, 0, 0, 0};
    uint64_t                                              remoteRetried_ = 0;
};

// CPU builds have no Heaviside traversal; the solver rejects MultipoleOrder::Heaviside there.
template <class DomainType, class DataType>
class HeavisideHolderCpu {
    using Tf = typename DomainType::RealType;

public:
    using Params = ryoanji::HeavisideParams<Tf>;
    [[noreturn]] static void unsupported() {
        throw std::runtime_error("Barnes-Hut: per-particle velocities (Heaviside multipoles) need a "
                                 "GPU build.");
    }
    void setEwaldSettings(const ryoanji::EwaldSettings&) {}
    void setHeavisideParams(const Params&) {}
    cstone::GroupView computeSpatialGroups(const DataType&, const DomainType&) { unsupported(); }
    void upsweep(const DataType&, const DomainType&) { unsupported(); }
    void traverse(cstone::GroupView, DataType&, const DomainType&) { unsupported(); }
    util::array<uint64_t, 5> readStats() const { return {0, 0, 0, 0, 0}; }
    uint64_t remoteEvents() const { return 0; }
    uint64_t retriedGroups() const { return 0; }
};

template <class DomainType, class DataType, class Acc>
using HeavisideHolder = std::conditional_t<cstone::execution::HaveGpu<Acc>{},
                                           HeavisideHolderGpu<DomainType, DataType>,
                                           HeavisideHolderCpu<DomainType, DataType>>;

// Selects the holder matching the build's accelerator, mirroring NbodyProp's
// MHolder_t. MType is the multipole expansion type (CartesianQuadrupole<Tmm>).
template <class MType, class DomainType, class DataType, class Acc>
using MultipoleHolder = std::conditional_t<cstone::execution::HaveGpu<Acc>{},
                                           MultipoleHolderGpu<MType, DomainType, DataType>,
                                           MultipoleHolderCpu<MType, DomainType, DataType>>;

}  // namespace ippl::nbody
